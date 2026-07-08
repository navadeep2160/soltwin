"""
SolTwin v8.1 — Configuration Loader
Pydantic-validated config with env var substitution.
"""

import os
import re
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field


class SourcePaths(BaseModel):
    parquet_path: Path
    blocks: Path
    validators: Path
    votes: Path
    votes_valid: Path
    asn_features: Path
    slot_features: Path
    validator_features: Path


class StorePaths(BaseModel):
    raw: Path
    processed: Path
    graphs: Path
    models: Path
    experiments: Path
    logs: Path
    checkpoints: Path


class DataPaths(BaseModel):
    raw_feature_store: Path
    graph_store: Path
    event_store: Path
    model_registry: Path
    training_datasets: Path
    simulation_outputs: Path


class SolanaConfig(BaseModel):
    rpc_url: str
    helius_api_key: Optional[str] = None


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "json"
    file: Optional[Path] = None


class FeaturesConfig(BaseModel):
    baseline_window: int = 432000
    baseline_start: int = 1000
    l2_graph_interval: int = 10


class ModelsConfig(BaseModel):
    embedding_dim: int = 128
    device: str = "cuda"


class DashboardConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080


class SolTwinConfig(BaseModel):
    source: SourcePaths
    store: StorePaths
    data: DataPaths
    solana: SolanaConfig
    logging: LoggingConfig
    features: FeaturesConfig
    models: ModelsConfig
    dashboard: DashboardConfig


def _substitute_env(value: Any) -> Any:
    """Replace ${VAR} or ${VAR:-default} with environment values."""
    if isinstance(value, str):
        pattern = re.compile(r'\$\{([^}]+)\}')

        def replacer(m):
            expr = m.group(1)
            if ":-" in expr:
                var, default = expr.split(":-", 1)
                return os.getenv(var, default)
            return os.getenv(expr, "")

        return pattern.sub(replacer, value)
    elif isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


def load_config(path: Path = Path("config/paths.yaml")) -> SolTwinConfig:
    """Load and validate configuration."""
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    substituted = _substitute_env(raw)
    config = SolTwinConfig(**substituted)

    for section in [config.store, config.data]:
        for field_name in section.model_fields:
            p = getattr(section, field_name)
            p.mkdir(parents=True, exist_ok=True)

    if config.logging.file:
        config.logging.file.parent.mkdir(parents=True, exist_ok=True)

    return config


_config: Optional[SolTwinConfig] = None


def get_config() -> SolTwinConfig:
    """Lazy-loaded global config."""
    global _config
    if _config is None:
        _config = load_config()
    return _config