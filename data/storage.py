"""Local storage: SQLite for metadata, Parquet for time series.

Zero-ops storage solution — no database server needed.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class LocalStorage:
    """SQLite + Parquet storage for market data.

    - SQLite: metadata, asset registry, fetch history
    - Parquet: OHLCV time series (fast columnar reads)
    """

    def __init__(self, storage_dir: str | Path = "data/storage") -> None:
        self._dir = Path(storage_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._parquet_dir = self._dir / "parquet"
        self._parquet_dir.mkdir(exist_ok=True)
        self._db_path = self._dir / "metadata.db"
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fetch_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    start_date TEXT,
                    end_date TEXT,
                    rows_fetched INTEGER,
                    fetched_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS assets (
                    symbol TEXT PRIMARY KEY,
                    name TEXT,
                    asset_class TEXT,
                    metadata TEXT
                )
            """)

    # -- Parquet (time series) --

    def save_ohlcv(self, symbol: str, df: pd.DataFrame) -> None:
        """Save OHLCV data to Parquet."""
        path = self._parquet_path(symbol)
        existing = self.load_ohlcv(symbol)
        if existing is not None and not existing.empty:
            df = pd.concat([existing, df])
            df = df[~df.index.duplicated(keep="last")]
            df.sort_index(inplace=True)
        df.to_parquet(path)
        logger.debug("Saved %d rows for %s", len(df), symbol)

    def load_ohlcv(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load OHLCV data from Parquet."""
        path = self._parquet_path(symbol)
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def _parquet_path(self, symbol: str) -> Path:
        safe = symbol.replace("/", "_").replace("^", "_")
        return self._parquet_dir / f"{safe}.parquet"

    # -- SQLite (metadata) --

    def log_fetch(
        self,
        symbol: str,
        provider: str,
        start_date: str,
        end_date: str | None,
        rows: int,
    ) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO fetch_log (symbol, provider, start_date, end_date, rows_fetched, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (symbol, provider, start_date, end_date, rows, datetime.now(UTC).isoformat()),
            )

    def register_asset(
        self,
        symbol: str,
        name: str = "",
        asset_class: str = "equity",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO assets (symbol, name, asset_class, metadata) VALUES (?, ?, ?, ?)",
                (symbol, name, asset_class, json.dumps(metadata or {})),
            )

    def list_assets(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self._db_path) as conn:
            cursor = conn.execute("SELECT symbol, name, asset_class, metadata FROM assets")
            return [
                {
                    "symbol": row[0],
                    "name": row[1],
                    "asset_class": row[2],
                    "metadata": json.loads(row[3]),
                }
                for row in cursor.fetchall()
            ]

    def list_available_symbols(self) -> list[str]:
        """List symbols that have Parquet data stored."""
        return [
            p.stem.replace("_", "/") if "_" in p.stem else p.stem
            for p in self._parquet_dir.glob("*.parquet")
        ]
