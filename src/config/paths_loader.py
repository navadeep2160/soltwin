"""Load paths from YAML config."""
import os
from pathlib import Path
from typing import Dict

import yaml

_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "paths.yaml"
def get_parquet_glob(directory: str) -> str:
    """Return DuckDB glob pattern for all parquet files in a directory."""
    d = Path(directory)
    if not d.exists():
        raise FileNotFoundError(f"Directory not found: {d}")
    files = list(d.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {d}")
    # DuckDB read_parquet accepts glob patterns
    return str(d / "*.parquet")
def load_paths(config_path: Path = _CONFIG_PATH) -> Dict:
    if not config_path.exists():
        raise FileNotFoundError(f"paths.yaml not found at {config_path}")
    with open(config_path) as f:
        return yaml.safe_load(f)

def get_latest_parquet(directory: str) -> Path:
    """Get the most recently modified parquet file in a directory."""
    d = Path(directory)
    files = sorted(d.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No parquet files found in {directory}")
    return files[-1]

_paths = None

def paths():
    global _paths
    if _paths is None:
        _paths = load_paths()
    return _paths