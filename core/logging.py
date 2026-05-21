"""Structured logger with audit trail for trading decisions.

Provides JSON-formatted logging for easy parsing and a separate
audit log for trade-related events that must be preserved.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JSONFormatter(logging.Formatter):
    """Format log records as JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data"):
            log_data["data"] = record.extra_data
        if record.exc_info and record.exc_info[0] is not None:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


class AuditLogger:
    """Append-only audit log for trading decisions.

    Every trade, risk event, and kill switch activation gets
    an immutable record here.
    """

    def __init__(self, log_dir: str | Path = "logs") -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._audit_file = self._log_dir / "audit.jsonl"

    def log(self, event_type: str, data: dict[str, Any]) -> None:
        """Append an audit entry."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            **data,
        }
        with open(self._audit_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def read(self, event_type: str | None = None) -> list[dict[str, Any]]:
        """Read audit entries, optionally filtered by event type."""
        if not self._audit_file.exists():
            return []
        entries = []
        with open(self._audit_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if event_type is None or entry.get("event_type") == event_type:
                    entries.append(entry)
        return entries


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path = "logs",
    json_format: bool = False,
) -> AuditLogger:
    """Configure platform logging.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        log_dir: Directory for log files.
        json_format: Use JSON formatting for console output.

    Returns:
        AuditLogger instance for trade audit trail.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger("platform")
    root_logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    if json_format:
        console_handler.setFormatter(JSONFormatter())
    else:
        console_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    root_logger.addHandler(console_handler)

    # File handler (always JSON)
    file_handler = logging.FileHandler(log_path / "platform.jsonl")
    file_handler.setFormatter(JSONFormatter())
    root_logger.addHandler(file_handler)

    return AuditLogger(log_dir=log_dir)
