"""
SolTwin v8.1 — Reproducibility Manifest
Git commit, config hash, environment capture.
"""

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from src.core.models import DatasetProvenance, ExperimentManifest


def get_git_commit() -> str:
    """Current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def config_hash(path: Path = Path("config/paths.yaml")) -> str:
    """SHA256 of config file."""
    h = hashlib.sha256()
    if path.exists():
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def capture_env() -> Dict[str, str]:
    """Python/PyTorch/CUDA environment."""
    import sys

    env = {"python_version": sys.version, "platform": sys.platform}
    try:
        import torch

        env["pytorch_version"] = torch.__version__
        env["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["cuda_version"] = str(torch.version.cuda)
            env["gpu_model"] = torch.cuda.get_device_name(0)
    except ImportError:
        env["pytorch_version"] = "not_installed"
    return env


def create_manifest(
    dataset_version: str,
    dataset_provenance: DatasetProvenance,
    model_version: str,
    attack_parameters: Dict[str, Any],
    random_seed: int = 42,
) -> ExperimentManifest:
    """Create new experiment manifest."""
    return ExperimentManifest(
        git_commit=get_git_commit(),
        config_hash=config_hash(),
        dataset_version=dataset_version,
        dataset_provenance=dataset_provenance,
        random_seed=random_seed,
        model_version=model_version,
        attack_parameters=attack_parameters,
        timestamp=datetime.utcnow(),
        environment=capture_env(),
    )