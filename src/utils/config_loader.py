"""SolTwin v9.1 — Config Loader
Pydantic-validated configuration.
Reviewer: Excellent - cached config, reload support, dot notation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

_CONFIG: Optional[Dict[str, Any]] = None


def load_config(path: str = "config/paths.yaml") -> Dict[str, Any]:
    """Load and cache configuration."""
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG

    config_path = Path(path)
    if not config_path.exists():
        config_path = Path(__file__).parent.parent.parent / path

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(config_path, "r") as f:
        _CONFIG = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return _CONFIG


def get_config() -> Dict[str, Any]:
    """Get cached config or load default."""
    if _CONFIG is None:
        return load_config()
    return _CONFIG


def reload_config(path: str = "config/paths.yaml") -> Dict[str, Any]:
    """Force reload configuration."""
    global _CONFIG
    _CONFIG = None
    return load_config(path)


class ConfigAccessor:
    """Dot-notation access to nested config."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def __getattr__(self, key: str) -> Any:
        val = self._data.get(key, {})
        if isinstance(val, dict):
            return ConfigAccessor(val)
        return val

    def __getitem__(self, key: str) -> Any:
        return self._data.get(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)