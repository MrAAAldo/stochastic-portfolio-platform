"""Tests for the FRED data provider (mocked, no API key needed)."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from spp.data.providers.fred import FREDProvider, FRED_SERIES


def _mock_fredapi():
    """Create a mock fredapi module and inject it into sys.modules."""
    mock_module = MagicMock()
    mock_fred_instance = MagicMock()
    mock_module.Fred.return_value = mock_fred_instance
    return mock_module, mock_fred_instance


class TestFREDProvider:

    def test_name(self):
        provider = FREDProvider(api_key=None)
        assert provider.name == "fred"

    def test_not_available_without_key(self):
        provider = FREDProvider(api_key=None)
        assert provider.is_available is False

    def test_resolve_alias(self):
        assert FRED_SERIES["treasury_10y"] == "DGS10"
        assert FRED_SERIES["treasury_2y"] == "DGS2"
        assert FRED_SERIES["fed_funds"] == "DFF"
        assert FRED_SERIES["fed_funds_target"] == "DFEDTARU"

    def test_fetch_series_mocked(self):
        mock_module, mock_instance = _mock_fredapi()
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        mock_data = pd.Series(np.random.uniform(3.5, 4.5, 100), index=dates)
        mock_instance.get_series.return_value = mock_data

        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key")
            result = provider.fetch_series("DGS10", start="2024-01-01")

        assert len(result) == 100
        assert result.name == "DGS10"
        assert result.index.name == "Date"

    def test_fetch_ohlcv_columns(self):
        mock_module, mock_instance = _mock_fredapi()
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        mock_data = pd.Series(4.0 * np.ones(50), index=dates)
        mock_instance.get_series.return_value = mock_data

        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key")
            df = provider.fetch_ohlcv("DGS10", start="2024-01-01")

        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert (df["Open"] == df["Close"]).all()
        assert (df["Volume"] == 0).all()

    def test_fetch_interest_rate_decimal(self):
        mock_module, mock_instance = _mock_fredapi()
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        mock_data = pd.Series(4.25 * np.ones(50), index=dates)
        mock_instance.get_series.return_value = mock_data

        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key")
            result = provider.fetch_interest_rate("treasury_10y", start="2024-01-01")

        assert np.isclose(result.iloc[0], 0.0425)

    def test_ensure_available_no_key(self):
        provider = FREDProvider(api_key=None)
        provider._available = False

        with pytest.raises(RuntimeError, match="FRED_API_KEY"):
            provider.fetch_series("DGS10")

    def test_supported_series(self):
        assert "treasury_10y" in FRED_SERIES
        assert "treasury_2y" in FRED_SERIES
        assert "fed_funds" in FRED_SERIES
        assert "vix" in FRED_SERIES

    def test_available_with_key_and_lib(self):
        mock_module, _ = _mock_fredapi()
        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key_123")
            assert provider.is_available is True

    def test_fetch_series_with_nans(self):
        """NaN gaps in FRED data should be filled via bfill+ffill."""
        mock_module, mock_instance = _mock_fredapi()
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        data = pd.Series([np.nan, np.nan, 4.0, 4.1, np.nan, 4.2, np.nan, 4.3, 4.4, np.nan], index=dates)
        mock_instance.get_series.return_value = data

        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key")
            result = provider.fetch_series("DGS10", start="2024-01-01")

        assert not result.isna().any(), "No NaN values should remain after bfill+ffill"
        assert len(result) > 0

    def test_fetch_series_all_nans(self):
        """All-NaN series should return empty after dropna."""
        mock_module, mock_instance = _mock_fredapi()
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        data = pd.Series([np.nan] * 5, index=dates)
        mock_instance.get_series.return_value = data

        with patch.dict(sys.modules, {"fredapi": mock_module}):
            provider = FREDProvider(api_key="test_key")
            result = provider.fetch_series("DGS10", start="2024-01-01")

        assert len(result) == 0
