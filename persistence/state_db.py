"""SQLite persistence for orchestrator state.

Stores market snapshots, trade logs, meta-allocation history, and daily
equity curves so that the system can recover from restarts and produce
post-hoc analysis.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class StateDB:
    """SQLite storage for multi-market orchestrator state.

    Tables:
    - market_state: latest per-market snapshot
    - daily_snapshots: end-of-day portfolio-level snapshots
    - trade_log: every executed trade
    - meta_allocation_history: meta-allocator weight decisions
    """

    def __init__(self, db_path: str = "data/orchestrator.db") -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    # ---- schema -----------------------------------------------------------

    def _create_tables(self) -> None:
        """Create tables if they don't exist."""
        cur = self._conn.cursor()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS market_state (
                market_name   TEXT PRIMARY KEY,
                total_value   REAL NOT NULL,
                cash          REAL NOT NULL DEFAULT 0,
                positions_json TEXT NOT NULL DEFAULT '{}',
                updated_at    TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS daily_snapshots (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                date                   TEXT NOT NULL,
                total_portfolio_value  REAL NOT NULL,
                market_values_json     TEXT NOT NULL DEFAULT '{}',
                meta_weights_json      TEXT NOT NULL DEFAULT '{}',
                created_at             TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS trade_log (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                market_name   TEXT NOT NULL,
                symbol        TEXT NOT NULL,
                side          TEXT NOT NULL,
                quantity      REAL NOT NULL,
                price         REAL NOT NULL,
                timestamp     TEXT NOT NULL,
                strategy_name TEXT NOT NULL DEFAULT ''
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS meta_allocation_history (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT NOT NULL,
                weights_json     TEXT NOT NULL,
                market_stats_json TEXT NOT NULL
            )
        """)

        self._conn.commit()

    # ---- write operations -------------------------------------------------

    def save_market_state(
        self,
        market_name: str,
        value: float,
        cash: float,
        positions: dict[str, Any],
    ) -> None:
        """Upsert the latest state for a single market.

        Args:
            market_name: Market identifier (e.g. "equity", "crypto").
            value: Total market value (positions + cash).
            cash: Cash held in this market's broker.
            positions: Dict of symbol -> position info for serialisation.
        """
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO market_state (market_name, total_value, cash, positions_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(market_name) DO UPDATE SET
                total_value = excluded.total_value,
                cash = excluded.cash,
                positions_json = excluded.positions_json,
                updated_at = excluded.updated_at
            """,
            (market_name, value, cash, json.dumps(positions), now),
        )
        self._conn.commit()

    def save_daily_snapshot(
        self,
        total_value: float,
        market_values: dict[str, float],
        weights: dict[str, float],
    ) -> None:
        """Record an end-of-day portfolio snapshot.

        Args:
            total_value: Aggregate portfolio value across all markets.
            market_values: Per-market values.
            weights: Meta-allocator weights applied.
        """
        now = datetime.now(UTC)
        self._conn.execute(
            """
            INSERT INTO daily_snapshots
                (date, total_portfolio_value, market_values_json, meta_weights_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                now.strftime("%Y-%m-%d"),
                total_value,
                json.dumps(market_values),
                json.dumps(weights),
                now.isoformat(),
            ),
        )
        self._conn.commit()

    def log_trade(
        self,
        market_name: str,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        strategy: str = "",
    ) -> None:
        """Record a single trade execution.

        Args:
            market_name: Which market this trade belongs to.
            symbol: Ticker / contract symbol.
            side: "buy" or "sell".
            qty: Number of shares/contracts.
            price: Execution price.
            strategy: Strategy name that generated the signal.
        """
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO trade_log
                (market_name, symbol, side, quantity, price, timestamp, strategy_name)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (market_name, symbol, side, qty, price, now, strategy),
        )
        self._conn.commit()

    def save_meta_allocation(
        self,
        weights: dict[str, float],
        stats: dict[str, Any],
    ) -> None:
        """Record a meta-allocation decision.

        Args:
            weights: The weights assigned to each market.
            stats: The MarketStats used to compute the weights.
        """
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO meta_allocation_history (timestamp, weights_json, market_stats_json)
            VALUES (?, ?, ?)
            """,
            (now, json.dumps(weights), json.dumps(stats)),
        )
        self._conn.commit()

    # ---- read operations --------------------------------------------------

    def get_latest_snapshot(self) -> dict[str, Any] | None:
        """Return the most recent daily snapshot, or None if empty."""
        row = self._conn.execute(
            """
            SELECT date, total_portfolio_value, market_values_json,
                   meta_weights_json, created_at
            FROM daily_snapshots
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return {
            "date": row["date"],
            "total_portfolio_value": row["total_portfolio_value"],
            "market_values": json.loads(row["market_values_json"]),
            "meta_weights": json.loads(row["meta_weights_json"]),
            "created_at": row["created_at"],
        }

    def get_trade_history(
        self,
        market_name: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return recent trades, optionally filtered by market.

        Args:
            market_name: If provided, filter to this market only.
            limit: Maximum number of records to return.

        Returns:
            List of trade dicts, newest first.
        """
        if market_name is not None:
            rows = self._conn.execute(
                """
                SELECT market_name, symbol, side, quantity, price,
                       timestamp, strategy_name
                FROM trade_log
                WHERE market_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (market_name, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT market_name, symbol, side, quantity, price,
                       timestamp, strategy_name
                FROM trade_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "market_name": r["market_name"],
                "symbol": r["symbol"],
                "side": r["side"],
                "quantity": r["quantity"],
                "price": r["price"],
                "timestamp": r["timestamp"],
                "strategy_name": r["strategy_name"],
            }
            for r in rows
        ]

    def get_equity_curve(self, days: int = 30) -> list[dict[str, Any]]:
        """Return the equity curve from daily snapshots.

        Args:
            days: Maximum number of days to return.

        Returns:
            List of {date, total_portfolio_value} dicts, oldest first.
        """
        rows = self._conn.execute(
            """
            SELECT date, total_portfolio_value, market_values_json
            FROM daily_snapshots
            ORDER BY id DESC
            LIMIT ?
            """,
            (days,),
        ).fetchall()

        # Reverse so oldest is first
        return [
            {
                "date": r["date"],
                "total_portfolio_value": r["total_portfolio_value"],
                "market_values": json.loads(r["market_values_json"]),
            }
            for r in reversed(rows)
        ]

    # ---- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
