"""Scenario Engine core context.

Defines the immutable ScenarioContext and EngineConfig that serve as the
backbone for all Scenario Engine operations. Every downstream module receives
a ScenarioContext instead of scattered parameters.

References:
    - SolTwin v9.1 Bible v2.1: FROZEN SCHEMA 2
    - Scenario Engine v1.3 Spec: Section 9.4 (Manifest Schema)
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..version import (
    CONFIG_VERSION,
    ENGINE_VERSION,
    MANIFEST_VERSION,
    SCHEMA_VERSION,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared canonical hash utility (single implementation, everyone uses it)
# ---------------------------------------------------------------------------

def canonical_hash(obj: Any) -> str:
    """Compute a deterministic SHA256 hash of any JSON-serializable object.

    Uses canonical JSON serialization:
        - sort_keys=True (deterministic key ordering)
        - separators=(",", ":") (no whitespace)
        - ensure_ascii=False (unicode support)
        - NO default=str — raises TypeError on non-serializable objects

    Args:
        obj: Any JSON-serializable object (dict, list, str, int, float, bool, None)

    Returns:
        SHA256 hex digest string

    Raises:
        TypeError: If obj contains non-JSON-serializable types (Path, datetime, etc.)
    """
    data = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Severity Enum
# ---------------------------------------------------------------------------

class Severity(Enum):
    """Scenario severity levels.

    Controls the intensity, coverage, and duration of a scenario.
    """
    MILD = ("mild", 0.1, 0.3)
    MODERATE = ("moderate", 0.3, 0.7)
    SEVERE = ("severe", 0.7, 1.0)

    def __init__(self, label: str, min_intensity: float, max_intensity: float):
        self.label = label
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity

    @classmethod
    def from_label(cls, label: str) -> Severity:
        """Lookup severity by string label."""
        for sev in cls:
            if sev.label == label:
                return sev
        raise ValueError(f"Unknown severity: {label!r}. Valid: {[s.label for s in cls]}")


# ---------------------------------------------------------------------------
# ExecutionMode Enum
# ---------------------------------------------------------------------------

class ExecutionMode(Enum):
    """Scenario engine execution modes."""
    SINGLE = "single"
    BATCH = "batch"
    COMPOSITION = "composition"


# ---------------------------------------------------------------------------
# ValidationLevel Enum
# ---------------------------------------------------------------------------

class ValidationLevel(Enum):
    """Validation strictness levels."""
    MINIMAL = "minimal"
    STANDARD = "standard"
    STRICT = "strict"


# ---------------------------------------------------------------------------
# ExportOptions (typed, immutable, IDE-autocomplete)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExportOptions:
    """Typed export configuration with IDE autocomplete and validation.

    Replaces open-ended Dict[str, bool] to prevent typos like
    export_options["banana"] = True.
    """
    parquet: bool = True
    json: bool = True
    reports: bool = True
    checksums: bool = True

    def to_dict(self) -> Dict[str, bool]:
        """Serialize to dictionary."""
        return {
            "parquet": self.parquet,
            "json": self.json,
            "reports": self.reports,
            "checksums": self.checksums,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExportOptions:
        """Deserialize from dictionary."""
        return cls(
            parquet=data.get("parquet", True),
            json=data.get("json", True),
            reports=data.get("reports", True),
            checksums=data.get("checksums", True),
        )


# ---------------------------------------------------------------------------
# Documented Assumptions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DocumentedAssumption:
    """A protocol assumption with documented provenance.

    Instead of hardcoding constants like "break-even stake = 4,850 SOL",
    we store them as documented assumptions with source and date.
    """
    name: str
    value: Any
    source: str
    date: str
    notes: str = ""


# ---------------------------------------------------------------------------
# EngineConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EngineConfig:
    """Immutable runtime configuration for the Scenario Engine.

    Centralizes all reproducibility fields. Every ScenarioContext contains
    an EngineConfig. This is the single source of truth for version info,
    environment, and execution parameters.
    """
    schema_version: str = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    manifest_version: str = MANIFEST_VERSION
    git_commit: str = "unknown"
    git_dirty: bool = False
    random_seed: int = 42
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    numpy_version: str = "unknown"
    pandas_version: str = "unknown"
    duckdb_version: str = "unknown"
    execution_mode: ExecutionMode = ExecutionMode.SINGLE
    validation_level: ValidationLevel = ValidationLevel.STANDARD
    export_options: ExportOptions = field(default_factory=ExportOptions)
    utc_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    os: str = field(default_factory=lambda: platform.system())
    cpu: str = field(default_factory=lambda: platform.machine())

    @classmethod
    def from_environment(
        cls,
        seed: int = 42,
        execution_mode: ExecutionMode = ExecutionMode.SINGLE,
        validation_level: ValidationLevel = ValidationLevel.STANDARD,
        export_options: Optional[ExportOptions] = None,
    ) -> EngineConfig:
        """Create an EngineConfig from the current environment."""
        git_commit = "unknown"
        git_dirty = False
        try:
            import subprocess
            repo_root = Path(__file__).parent.parent.parent
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=repo_root,
            )
            if result.returncode == 0:
                git_commit = result.stdout.strip()
                status = subprocess.run(
                    ["git", "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    cwd=repo_root,
                )
                git_dirty = len(status.stdout.strip()) > 0
        except Exception as e:
            logger.warning(f"Could not detect git commit: {e}")

        numpy_version = "unknown"
        pandas_version = "unknown"
        duckdb_version = "unknown"
        try:
            import numpy
            numpy_version = numpy.__version__
        except ImportError:
            pass
        try:
            import pandas
            pandas_version = pandas.__version__
        except ImportError:
            pass
        try:
            import duckdb
            duckdb_version = duckdb.__version__
        except ImportError:
            pass

        return cls(
            git_commit=git_commit,
            git_dirty=git_dirty,
            random_seed=seed,
            python_version=sys.version.split()[0],
            numpy_version=numpy_version,
            pandas_version=pandas_version,
            duckdb_version=duckdb_version,
            execution_mode=execution_mode,
            validation_level=validation_level,
            export_options=export_options or ExportOptions(),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for manifest storage."""
        return {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "manifest_version": self.manifest_version,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "random_seed": self.random_seed,
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
            "pandas_version": self.pandas_version,
            "duckdb_version": self.duckdb_version,
            "execution_mode": self.execution_mode.value,
            "validation_level": self.validation_level.value,
            "export_options": self.export_options.to_dict(),
            "utc_timestamp": self.utc_timestamp,
            "os": self.os,
            "cpu": self.cpu,
        }

    def compute_hash(self) -> str:
        """Compute SHA256 hash of this config for provenance."""
        return canonical_hash(self.to_dict())


# ---------------------------------------------------------------------------
# ScenarioArtifacts (with file sizes)
# ---------------------------------------------------------------------------

@dataclass
class ScenarioArtifacts:
    """File paths, checksums, and sizes for all exported artifacts."""
    baseline_l0_path: Optional[Path] = None
    mutated_l0_path: Optional[Path] = None
    baseline_l1_path: Optional[Path] = None
    mutated_l1_path: Optional[Path] = None
    graph_dir: Optional[Path] = None
    timeline_path: Optional[Path] = None
    overlay_path: Optional[Path] = None
    manifest_path: Optional[Path] = None
    validation_path: Optional[Path] = None
    report_dir: Optional[Path] = None
    hashes: Dict[str, str] = field(default_factory=dict)
    sizes_bytes: Dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of recorded artifacts."""
        return len(self.sizes_bytes)

    def __contains__(self, path: Path | str) -> bool:
        """Check if an artifact path is recorded."""
        path_str = str(path)
        return path_str in self.sizes_bytes

    def verify_checksums(self) -> Tuple[bool, List[str]]:
        """Verify all recorded checksums against actual files (streaming)."""
        failed = []
        for file_path_str, expected_hash in self.hashes.items():
            file_path = Path(file_path_str)
            if not file_path.exists():
                failed.append(f"{file_path_str}: FILE_NOT_FOUND")
                continue

            hasher = hashlib.sha256()
            try:
                with open(file_path, "rb") as f:
                    while chunk := f.read(1024 * 1024):
                        hasher.update(chunk)
            except OSError as e:
                failed.append(f"{file_path_str}: READ_ERROR ({e})")
                continue

            actual_hash = hasher.hexdigest()
            if actual_hash != expected_hash:
                failed.append(
                    f"{file_path_str}: HASH_MISMATCH "
                    f"(expected={expected_hash[:16]}..., actual={actual_hash[:16]}...)"
                )
        return len(failed) == 0, failed

    def verify_sizes(self) -> Tuple[bool, List[str]]:
        """Verify all recorded file sizes against actual files."""
        mismatched = []
        for file_path_str, expected_size in self.sizes_bytes.items():
            file_path = Path(file_path_str)
            if not file_path.exists():
                mismatched.append(f"{file_path_str}: FILE_NOT_FOUND")
                continue
            actual_size = file_path.stat().st_size
            if actual_size != expected_size:
                mismatched.append(
                    f"{file_path_str}: SIZE_MISMATCH "
                    f"(expected={expected_size}, actual={actual_size})"
                )
        return len(mismatched) == 0, mismatched

    def record_artifact(self, path: Path, compute_hash: bool = True) -> None:
        """Record a single artifact's hash and size (streaming)."""
        path_str = str(path)
        if not path.exists():
            logger.warning(f"Artifact not found, skipping: {path}")
            return

        self.sizes_bytes[path_str] = path.stat().st_size

        if compute_hash:
            hasher = hashlib.sha256()
            with open(path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    hasher.update(chunk)
            self.hashes[path_str] = hasher.hexdigest()


# ---------------------------------------------------------------------------
# ScenarioContext
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioContext:
    """Immutable context for a single scenario execution.

    This is the central object passed to every module. It contains all
    configuration needed to run a scenario, but no runtime state.
    """
    scenario_id: str
    execution_uuid: str
    family: str
    severity: Severity
    config: EngineConfig
    dataset_id: str
    source_dataset: Path
    source_sha256: str
    slot_range: Tuple[int, int]
    seed: int
    config_params: Mapping[str, Any] = field(default_factory=dict)
    assumptions: Mapping[str, DocumentedAssumption] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        """Validate context invariants."""
        if self.slot_range[0] >= self.slot_range[1]:
            raise ValueError(
                f"Invalid slot_range: start ({self.slot_range[0]}) must be "
                f"less than end ({self.slot_range[1]})"
            )

    @classmethod
    def from_yaml(
        cls,
        yaml_path: Path,
        dataset_id: str,
        source_dataset: Path,
        slot_range: Tuple[int, int],
        severity: Severity = Severity.MODERATE,
        seed: Optional[int] = None,
        engine_config: Optional[EngineConfig] = None,
    ) -> ScenarioContext:
        """Create a ScenarioContext from a YAML config file."""
        import yaml

        config = engine_config or EngineConfig.from_environment()
        use_seed = seed if seed is not None else config.random_seed

        with open(yaml_path, "r") as f:
            yaml_params = yaml.safe_load(f) or {}

        scenario_id = yaml_params.get("scenario_id", yaml_path.stem)
        family = yaml_params.get("family", yaml_path.stem)

        source_sha256 = cls._compute_dataset_hash(source_dataset)

        assumptions: Dict[str, DocumentedAssumption] = {}
        for assumption in yaml_params.get("assumptions", []):
            da = DocumentedAssumption(
                name=assumption["name"],
                value=assumption["value"],
                source=assumption["source"],
                date=assumption["date"],
                notes=assumption.get("notes", ""),
            )
            assumptions[da.name] = da

        return cls(
            scenario_id=scenario_id,
            execution_uuid=str(uuid.uuid4()),
            family=family,
            severity=severity,
            config=config,
            dataset_id=dataset_id,
            source_dataset=source_dataset,
            source_sha256=source_sha256,
            slot_range=slot_range,
            seed=use_seed,
            config_params=yaml_params,
            assumptions=assumptions,
        )

    @staticmethod
    def _compute_dataset_hash(source_dataset: Path) -> str:
        """Compute SHA256 of entire dataset directory.

        Hashes all .parquet and .json files in sorted order for determinism.
        """
        hasher = hashlib.sha256()
        dataset_path = Path(source_dataset)

        if not dataset_path.exists():
            return "DATASET_NOT_FOUND"

        files = sorted(
            f for f in dataset_path.rglob("*")
            if f.is_file() and f.suffix in (".parquet", ".json", ".yaml", ".yml")
        )

        if not files:
            return "DATASET_EMPTY"

        for file_path in files:
            rel_path = str(file_path.relative_to(dataset_path)).encode("utf-8")
            hasher.update(rel_path)
            hasher.update(b"\x00")

            with open(file_path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    hasher.update(chunk)
            hasher.update(b"\x00")

        return hasher.hexdigest()

    def get_assumption(self, name: str) -> Optional[DocumentedAssumption]:
        """O(1) lookup of a documented assumption by name."""
        return self.assumptions.get(name)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for manifest storage."""
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "execution_uuid": self.execution_uuid,
            "family": self.family,
            "severity": self.severity.label,
            "dataset_id": self.dataset_id,
            "source_dataset": str(self.source_dataset),
            "source_sha256": self.source_sha256,
            "slot_range": self.slot_range,
            "seed": self.seed,
            "config": self.config.to_dict(),
            "assumptions": {
                name: {
                    "name": a.name,
                    "value": a.value,
                    "source": a.source,
                    "date": a.date,
                    "notes": a.notes,
                }
                for name, a in self.assumptions.items()
            },
        }

    def compute_hash(self) -> str:
        """Compute SHA256 hash of this context for provenance."""
        return canonical_hash(self.to_dict())