"""Tests for configuration loading."""

import os
import tempfile

import pytest
import yaml

from spp.core.config import (
    PlatformConfig,
    load_config,
    get_default_config_path,
)


class TestLoadConfig:
    def test_default_config(self):
        cfg = load_config()
        assert cfg.version == "0.1.0"
        assert cfg.model_parameters.mu == 0.10
        assert cfg.risk_limits.max_drawdown_pct == 0.08

    def test_load_from_yaml(self):
        data = {
            "model_parameters": {"mu": 0.15, "sigma": 0.25},
            "risk_limits": {"max_drawdown_pct": 0.05},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(data, f)
            f.flush()
            cfg = load_config(f.name)

        os.unlink(f.name)
        assert cfg.model_parameters.mu == 0.15
        assert cfg.model_parameters.sigma == 0.25
        assert cfg.risk_limits.max_drawdown_pct == 0.05
        # Defaults preserved for unspecified fields
        assert cfg.model_parameters.gamma == 0.50

    def test_nonexistent_file_uses_defaults(self):
        cfg = load_config("/nonexistent/path.yaml")
        assert cfg.model_parameters.mu == 0.10

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("SPP_MODEL_PARAMETERS__MU", "0.12")
        cfg = load_config()
        assert cfg.model_parameters.mu == 0.12

    def test_env_override_bool(self, monkeypatch):
        monkeypatch.setenv("SPP_DATA__ALPACA_ENABLED", "true")
        cfg = load_config()
        assert cfg.data.alpaca_enabled is True

    def test_default_config_path(self):
        path = get_default_config_path()
        assert path.name == "default.yaml"
        assert path.exists()


class TestPlatformConfig:
    def test_model_parameters_defaults(self):
        cfg = PlatformConfig()
        mp = cfg.model_parameters
        assert mp.mu == 0.10
        assert mp.sigma == 0.20
        assert mp.a == 0.50
        assert mp.b == 0.05
        assert mp.eta == 0.02
        assert mp.rho == 0.30
        assert mp.gamma == 0.50
        assert mp.alpha == 0.02
        assert mp.X0 == 100.0
        assert mp.r0 == 0.03
        assert mp.T == 1.0

    def test_strategy_defaults(self):
        cfg = PlatformConfig()
        assert cfg.strategy.default_strategy == "merton_vasicek"
        assert cfg.strategy.utility_type == "log"

    def test_execution_defaults(self):
        cfg = PlatformConfig()
        assert cfg.execution.broker == "simulated"
        assert cfg.execution.paper_trading is True
