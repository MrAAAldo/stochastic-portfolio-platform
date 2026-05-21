"""Shared pytest fixtures for SPP tests.

Tests in this directory assume API keys are NOT present in the
environment, so that providers/notifiers default to unavailable.
This conftest auto-clears the relevant variables for the duration of
each test, preventing leakage from a developer's local .env.
"""

from __future__ import annotations

import os

import pytest


# Environment variables that may leak from .env into provider/notifier
# tests and accidentally make them "available" when the test is
# explicitly checking the unavailable path.
_API_ENV_VARS = (
    "ALPHA_VANTAGE_API_KEY",
    "FINNHUB_API_KEY",
    "FRED_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "BANXICO_SIE_TOKEN",
)


@pytest.fixture(autouse=True)
def _clear_api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-clear API-related env vars before every test."""
    for var in _API_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
