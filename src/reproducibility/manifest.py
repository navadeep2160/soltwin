"""
SolTwin v8.1.1 — Reproducibility Manifest
Rich environment capture, timezone.utc, frozen output.
"""

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

from src.core.models import DatasetProvenance, ExperimentManifest
from src.utils.exceptions import ReproducibilityError


def get_git_commit() -> str:
    """Current git commit hash + dirty flag."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

        return f"{commit}-dirty" if dirty else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def config_hash(path: Path = Path("config/paths.yaml")) -> str:
    """SHA256 of config file."""
    h = hashlib.sha256()
    if path.exists():
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def capture_env() -> Mapping[str, str]:
    """Capture comprehensive environment."""
    import sys

    env: Dict[str, str] = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": sys.platform,
        "platform_machine": platform.machine(),
        "platform_processor": platform.processor(),
        "hostname": platform.node(),
        "cpu_count": str(os.cpu_count() or 0),
    }

    # Memory info
    try:
        import psutil
        mem = psutil.virtual_memory()
        env["ram_total_gb"] = f"{mem.total / (1024**3):.1f}"
        env["ram_available_gb"] = f"{mem.available / (1024**3):.1f}"
    except ImportError:
        pass

    # PyTorch / CUDA
    try:
        import torch
        env["pytorch_version"] = torch.__version__
        env["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["cuda_version"] = str(torch.version.cuda)
            env["gpu_model"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = str(torch.cuda.device_count())
            env["gpu_memory_mb"] = str(torch.cuda.get_device_properties(0).total_memory // (1024**2))
    except ImportError:
        env["pytorch_version"] = "not_installed"

    # Other key packages
    for pkg in ["torch_geometric", "duckdb", "pandas", "numpy", "pydantic"]:
        try:
            mod = __import__(pkg)
            env[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            env[f"{pkg}_version"] = "not_installed"

    return env


def create_manifest(
    dataset_version: str,
    dataset_provenance: DatasetProvenance,
    model_version: str,
    attack_parameters: Mapping[str, Any],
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
        timestamp=datetime.now(timezone.utc),
        environment=capture_env(),
    )