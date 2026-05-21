"""Polymarket CLOB data provider.

Fetches prediction market contract prices and market metadata from
Polymarket's public CLOB API (https://clob.polymarket.com).

Optional dependency: py-clob-client (pip install py-clob-client)
Falls back to raw ``requests`` if the SDK is not installed.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, UTC
from typing import Any, Optional

import pandas as pd
import requests

from .base import DataProvider

logger = logging.getLogger(__name__)

# Try to import the Polymarket CLOB client SDK
_HAS_CLOB_CLIENT = False
try:
    from py_clob_client.client import ClobClient  # type: ignore[import-untyped]

    _HAS_CLOB_CLIENT = True
except ImportError:
    pass

_BASE_URL = "https://clob.polymarket.com"


class PolymarketProvider(DataProvider):
    """Polymarket prediction-market data provider.

    Uses the public Polymarket CLOB REST API to fetch contract price
    history and market metadata.  No authentication is required for
    read-only market data.

    Usage:
        provider = PolymarketProvider()
        df = provider.fetch_ohlcv("0x...", start="2024-01-01")
        markets = provider.fetch_markets("election", limit=5)
    """

    def __init__(self, base_url: str = _BASE_URL) -> None:
        self._base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})

    # ------------------------------------------------------------------
    # DataProvider interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "polymarket"

    @property
    def is_available(self) -> bool:
        """True when either py-clob-client or plain requests is usable."""
        return True  # requests is always available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch contract price history as OHLCV DataFrame.

        ``symbol`` is the Polymarket *condition_id* (token ID) of the
        contract.  The CLOB API ``/prices-history`` endpoint returns
        timestamped price snapshots which are resampled into daily OHLCV
        bars.

        Returns:
            DataFrame with columns [Open, High, Low, Close, Volume] and
            a DatetimeIndex named ``Date``.  Returns an empty DataFrame
            when no data is available.
        """
        empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        try:
            # Convert dates to UNIX timestamps (seconds)
            start_ts = int(pd.Timestamp(str(start), tz="UTC").timestamp())
            end_ts = (
                int(pd.Timestamp(str(end), tz="UTC").timestamp())
                if end
                else int(datetime.now(UTC).timestamp())
            )

            url = f"{self._base_url}/prices-history"
            params: dict[str, Any] = {
                "market": symbol,
                "startTs": start_ts,
                "endTs": end_ts,
                "fidelity": 1440,  # daily resolution (minutes)
            }

            resp = self._session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            # The API returns {"history": [{"t": <unix_ts>, "p": <price>}, ...]}
            history = data if isinstance(data, list) else data.get("history", [])

            if not history:
                logger.info("No price history for contract %s", symbol)
                return empty

            records = []
            for point in history:
                ts = point.get("t")
                price = point.get("p")
                if ts is None or price is None:
                    continue
                records.append({
                    "timestamp": pd.Timestamp(ts, unit="s", tz="UTC"),
                    "price": float(price),
                })

            if not records:
                return empty

            df = pd.DataFrame(records)
            df["date"] = df["timestamp"].dt.normalize()

            # Resample into daily OHLCV
            daily = df.groupby("date")["price"].agg(
                Open="first",
                High="max",
                Low="min",
                Close="last",
            )
            daily["Volume"] = df.groupby("date")["price"].count().astype(float)
            daily.index.name = "Date"
            daily = daily.sort_index()

            # Filter date range
            if start:
                daily = daily[daily.index >= pd.Timestamp(str(start), tz="UTC").normalize()]
            if end:
                daily = daily[daily.index <= pd.Timestamp(str(end), tz="UTC").normalize()]

            return daily

        except requests.RequestException as exc:
            logger.error("Polymarket API request failed: %s", exc)
            return empty
        except (KeyError, ValueError, TypeError) as exc:
            logger.error("Failed to parse Polymarket response: %s", exc)
            return empty

    # ------------------------------------------------------------------
    # Polymarket-specific: market search
    # ------------------------------------------------------------------

    def fetch_markets(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search for Polymarket markets by keyword.

        Returns a list of dicts, each containing:
            - condition_id: str  (unique market identifier)
            - question: str      (human-readable question)
            - outcome: str       (outcome label, e.g. "Yes" / "No")
            - price: float       (current mid-price, 0-1)
            - volume: float      (total volume traded)

        Returns an empty list when no results are found.
        """
        try:
            url = f"{self._base_url}/markets"
            params: dict[str, Any] = {
                "limit": limit,
            }
            # Some CLOB API versions accept a "next_cursor" / search param
            if query:
                params["tag"] = query

            resp = self._session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            raw = resp.json()

            # API returns {"data": [...]} or a plain list
            markets_list = raw if isinstance(raw, list) else raw.get("data", [])

            results: list[dict[str, Any]] = []
            for mkt in markets_list:
                # Extract fields with safe defaults
                condition_id = mkt.get("condition_id", mkt.get("id", ""))
                question = mkt.get("question", mkt.get("description", ""))
                tokens = mkt.get("tokens", [])

                if tokens:
                    for token in tokens:
                        results.append({
                            "condition_id": condition_id,
                            "question": question,
                            "outcome": token.get("outcome", ""),
                            "price": float(token.get("price", 0.0)),
                            "volume": float(mkt.get("volume", 0.0)),
                        })
                else:
                    # Flat structure (no tokens array)
                    results.append({
                        "condition_id": condition_id,
                        "question": question,
                        "outcome": mkt.get("outcome", ""),
                        "price": float(mkt.get("price", 0.0)),
                        "volume": float(mkt.get("volume", 0.0)),
                    })

            # Filter by query in question text (case-insensitive)
            if query:
                q_lower = query.lower()
                results = [
                    r for r in results
                    if q_lower in r["question"].lower()
                    or q_lower in r.get("outcome", "").lower()
                ]

            return results[:limit]

        except requests.RequestException as exc:
            logger.error("Polymarket markets search failed: %s", exc)
            return []
        except (KeyError, ValueError, TypeError) as exc:
            logger.error("Failed to parse Polymarket markets response: %s", exc)
            return []
