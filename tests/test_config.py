"""
SolTwin v8.1.1 — Config Loader Tests
Path resolution, validation, frozen models.
"""

import pytest
from pydantic import ValidationError

from src.utils.config_loader import load_config, PROJECT_ROOT
from src.utils.exceptions import ConfigError


def test_project_root_exists():
    assert PROJECT_ROOT.exists()
    assert (PROJECT_ROOT / "config").exists()


def test_config_loads():
    cfg = load_config()
    assert cfg.models.device in ("cuda", "cpu")
    assert cfg.features.l2_graph_interval > 0


def test_config_frozen():
    cfg = load_config()
    with pytest.raises(ValidationError):
        cfg.models.embedding_dim = 999


def test_source_paths_resolved():
    cfg = load_config()
    # All source paths should be absolute
    assert cfg.source.votes_valid.is_absolute()
    assert cfg.source.slot_features.is_absolute()


def test_device_auto_fallback():
    # If CUDA not available, should fallback to CPU
    cfg = load_config()
    if cfg.models.device == "cpu":
        # Either no GPU or explicitly set
        pass  # Valid state