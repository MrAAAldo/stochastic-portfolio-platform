"""Configuration loader with YAML + Pydantic validation.

Loads config from YAML files with environment variable overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from .models import AssetClass, RiskLimits


# ---------------------------------------------------------------------------
# Config Sections
# ---------------------------------------------------------------------------

class ModelParameters(BaseModel):
    """Thesis model parameters (Table 1)."""

    mu: float = 0.10
    sigma: float = 0.20
    a: float = 0.50
    b: float = 0.05
    eta: float = 0.02
    rho: float = 0.30
    gamma: float = 0.50
    alpha: float = 0.02
    X0: float = 100.0
    r0: float = 0.03
    T: float = 1.0


def _default_spp_dir() -> str:
    """Return platform-local data directory (~/.spp)."""
    return str(Path.home() / ".spp")


class DataConfig(BaseModel):
    """Data pipeline configuration."""

    cache_dir: str = ""
    storage_dir: str = ""

    def model_post_init(self, __context: Any) -> None:
        base = Path(_default_spp_dir())
        if not self.cache_dir:
            self.cache_dir = str(base / "cache")
        if not self.storage_dir:
            self.storage_dir = str(base / "storage")
    default_start_date: str = "2020-01-01"
    yahoo_enabled: bool = True
    alpaca_enabled: bool = False
    fred_enabled: bool = False
    alpha_vantage_enabled: bool = False
    finnhub_enabled: bool = False
    crypto_enabled: bool = False
    polymarket_enabled: bool = False
    binance_enabled: bool = False
    oanda_enabled: bool = False
    kalshi_enabled: bool = False


class StrategyConfig(BaseModel):
    """Strategy engine configuration."""

    default_strategy: str = "merton_vasicek"
    utility_type: str = "log"
    rebalance_threshold_pct: float = 0.05
    rebalance_frequency_days: int = 30
    lookback_days: int = 252
    estimation_method: str = "mle"


class ExecutionConfig(BaseModel):
    """Execution / broker configuration."""

    broker: str = "simulated"
    paper_trading: bool = True
    max_slippage_bps: float = 10.0
    commission_per_share: float = 0.0


class DashboardConfig(BaseModel):
    """Dashboard configuration."""

    port: int = 8501
    refresh_seconds: int = 60


class AssetEntry(BaseModel):
    """An asset in the universe."""

    symbol: str
    name: str = ""
    asset_class: AssetClass = AssetClass.EQUITY
    weight_hint: float = 0.0


class UniverseConfig(BaseModel):
    """Asset universe configuration."""

    assets: list[AssetEntry] = Field(default_factory=list)
    benchmark: str = "SPY"


class MarketEntry(BaseModel):
    """Configuration for a single market in multi-market mode."""

    market_type: str = "equity"
    enabled: bool = False
    provider_name: str = ""
    broker_name: str = ""
    strategy_name: str = ""
    symbols: list[str] = Field(default_factory=list)
    max_allocation_pct: float = 0.30
    paper: bool = True


class MarketsConfig(BaseModel):
    """Multi-market orchestrator configuration."""

    gamma: float = 0.50
    total_capital: float = 100_000.0
    rebalance_hours: int = 24
    markets: dict[str, MarketEntry] = Field(default_factory=dict)


class TelegramConfig(BaseModel):
    """Telegram notification configuration."""

    bot_token: str = ""
    chat_id: str = ""
    enabled: bool = False


class SchedulerConfig(BaseModel):
    """Daily runner configuration."""

    run_hour: int = 9
    run_minute: int = 30
    timezone: str = "America/New_York"
    enabled: bool = False


# ---------------------------------------------------------------------------
# Root Config
# ---------------------------------------------------------------------------

class PlatformConfig(BaseModel):
    """Root configuration for the entire platform."""

    version: str = "0.1.0"
    name: str = "stochastic-portfolio-platform"
    model_parameters: ModelParameters = Field(default_factory=ModelParameters)
    risk_limits: RiskLimits = Field(default_factory=RiskLimits)
    data: DataConfig = Field(default_factory=DataConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    markets: MarketsConfig = Field(default_factory=MarketsConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

_ENV_PREFIX = "SPP_"


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Override nested config values from environment variables.

    Convention: SPP_SECTION__KEY=value  (double underscore for nesting)
    Example: SPP_RISK_LIMITS__MAX_DRAWDOWN_PCT=0.05
    """
    for key, value in os.environ.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        parts = key[len(_ENV_PREFIX) :].lower().split("__")
        target = data
        for part in parts[:-1]:
            if part not in target:
                target[part] = {}
            target = target[part]
        # Try to parse as number or bool
        final_key = parts[-1]
        if value.lower() in ("true", "false"):
            target[final_key] = value.lower() == "true"
        else:
            try:
                target[final_key] = float(value)
                if target[final_key] == int(target[final_key]):
                    target[final_key] = int(target[final_key])
            except ValueError:
                target[final_key] = value
    return data


def load_config(path: Optional[str | Path] = None) -> PlatformConfig:
    """Load platform configuration from a YAML file.

    Args:
        path: Path to YAML config file. If None, uses default config.

    Returns:
        Validated PlatformConfig instance.
    """
    data: dict[str, Any] = {}

    if path is not None:
        config_path = Path(path)
        if config_path.exists():
            with open(config_path) as f:
                data = yaml.safe_load(f) or {}

    data = _apply_env_overrides(data)
    return PlatformConfig(**data)


def get_default_config_path() -> Path:
    """Return path to the default config file."""
    return Path(__file__).parent.parent / "config" / "default.yaml"
