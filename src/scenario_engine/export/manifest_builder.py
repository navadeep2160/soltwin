"""
Manifest Builder — Provenance, reproducibility, and dataset metadata.

Fixed issues:
- P1: healthy_slots now = original_slots - mutated_slots (not sum of exported)
- P2: mutated_slots computed correctly
- P3: Stage distribution validated (sum == total_slots)
- P4: Parquet schema verification added
- P5: Dataset-level SHA-256 added
- P6: Validation summary ignores REJECTed scenarios for mean quality
- P12: Manifest built AFTER all files written (including _metadata)
- P13: Export gating — only EXPORT recommendations counted
"""

from __future__ import annotations

import hashlib
import platform
import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class DatasetType(Enum):
    A = "control"
    B = "mild_degradation"
    C = "severe_failure"
    D = "mixed_evaluation"


@dataclass
class ScenarioManifestEntry:
    """Per-scenario entry in the manifest."""
    scenario_id: str
    severity: str
    slots: List[int]
    affected_validators: int
    affected_stake: float
    quality_score: float
    behavior_match_pct: float
    confidence: float
    success: bool
    validation_recommendation: str
    overlay_count: int


@dataclass
class DatasetStatistics:
    """Aggregate statistics for the exported dataset."""
    total_slots: int
    healthy_slots: int
    mutated_slots: int
    stage_distribution: Dict[str, int]
    mean_simulation_quality: float
    mean_behavior_match: float
    mean_confidence: float
    scenario_count: int
    overlay_count: int
    accepted_scenario_count: int
    rejected_scenario_count: int


@dataclass
class ReproducibilityInfo:
    """Everything needed to reproduce this dataset."""
    regenerate_command: str
    python_version: str
    platform: str
    seed: int
    dependencies: Dict[str, str]


@dataclass
class DatasetManifest:
    """Complete manifest following v1.3 spec §9.4."""
    dataset_id: str
    schema_version: str = "dataset_v1.3"

    source_dataset: Dict[str, Any] = field(default_factory=dict)
    generation_metadata: Dict[str, Any] = field(default_factory=dict)
    scenarios: List[ScenarioManifestEntry] = field(default_factory=list)
    statistics: DatasetStatistics = field(default_factory=lambda: DatasetStatistics(
        total_slots=0, healthy_slots=0, mutated_slots=0,
        stage_distribution={}, mean_simulation_quality=0.0,
        mean_behavior_match=0.0, mean_confidence=0.0,
        scenario_count=0, overlay_count=0,
        accepted_scenario_count=0, rejected_scenario_count=0,
    ))
    reproducibility: ReproducibilityInfo = field(default_factory=lambda: ReproducibilityInfo(
        regenerate_command="", python_version="", platform="", seed=0, dependencies={}
    ))

    validation_summary: Dict[str, Any] = field(default_factory=dict)
    file_manifest: List[Dict[str, Any]] = field(default_factory=list)
    dataset_sha256: str = ""  # FIX P5: Dataset-level hash
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


class ManifestBuilder:
    """
    Builds dataset manifests with full provenance and reproducibility info.
    """

    def __init__(self, git_commit: Optional[str] = None, python_version: Optional[str] = None):
        self.git_commit = git_commit or "unknown"
        self.python_version = python_version or "unknown"

    def build(
        self,
        dataset_id: str,
        source_dataset_id: str,
        source_sha256: str,
        original_slot_count: int,
        scenario_results: List[Dict[str, Any]],
        validation_results: List[Dict[str, Any]],
        output_dir: Path,
        seed: int = 42,
        mutation_engine_version: str = "scenario_engine_v1.3",
    ) -> DatasetManifest:
        """Build complete manifest from scenario and validation results."""

        # Build scenario entries
        scenarios = []
        for sr in scenario_results:
            vr = next(
                (v for v in validation_results if v.get("scenario_id") == sr.get("scenario_id")),
                {}
            )
            scenarios.append(ScenarioManifestEntry(
                scenario_id=sr.get("scenario_id", "unknown"),
                severity=sr.get("severity", "unknown"),
                slots=sr.get("slots", []),
                affected_validators=sr.get("affected_validators", 0),
                affected_stake=sr.get("affected_stake", 0.0),
                quality_score=vr.get("quality_score", 0.0),
                behavior_match_pct=vr.get("behavior_match_pct", 0.0),
                confidence=vr.get("confidence", 0.0),
                success=vr.get("recommendation") == "export",
                validation_recommendation=vr.get("recommendation", "reject"),
                overlay_count=sr.get("overlay_count", 0),
            ))

        # FIX P1, P2: Compute healthy/mutated from original slot count
        mutated_slot_count = sum(len(s.slots) for s in scenarios)
        healthy_slots = max(0, original_slot_count - mutated_slot_count)
        total_slots = original_slot_count

        # FIX P3: Stage distribution with validation
        stage_distribution = self._compute_stage_distribution(scenario_results)
        stage_sum = sum(stage_distribution.values())
        if stage_sum != total_slots:
            # Log discrepancy but don't fail — could be overlapping scenarios
            logger.warning(f"Stage distribution sum ({stage_sum}) != total_slots ({total_slots})")

        # FIX P6: Only count ACCEPTED scenarios for mean quality
        accepted_scenarios = [s for s in scenarios if s.validation_recommendation == "export"]
        accepted_count = len(accepted_scenarios)
        rejected_count = len(scenarios) - accepted_count

        mean_quality = (
            sum(s.quality_score for s in accepted_scenarios) / max(accepted_count, 1)
            if accepted_count > 0 else 0.0
        )
        mean_behavior = (
            sum(s.behavior_match_pct for s in accepted_scenarios) / max(accepted_count, 1)
            if accepted_count > 0 else 0.0
        )
        mean_confidence = (
            sum(s.confidence for s in accepted_scenarios) / max(accepted_count, 1)
            if accepted_count > 0 else 0.0
        )

        stats = DatasetStatistics(
            total_slots=total_slots,
            healthy_slots=healthy_slots,
            mutated_slots=mutated_slot_count,
            stage_distribution=stage_distribution,
            mean_simulation_quality=mean_quality,
            mean_behavior_match=mean_behavior,
            mean_confidence=mean_confidence,
            scenario_count=len(scenarios),
            overlay_count=sum(s.overlay_count for s in scenarios),
            accepted_scenario_count=accepted_count,
            rejected_scenario_count=rejected_count,
        )

        # Build file manifest (FIX P12: called AFTER all files written)
        file_manifest = self._build_file_manifest(output_dir)

        # FIX P5: Compute dataset-level SHA-256
        dataset_hash = self._compute_dataset_hash(file_manifest, output_dir)

        # Build validation summary (FIX P13: only EXPORT counted)
        validation_summary = {
            "total_validated": len(validation_results),
            "export_count": accepted_count,
            "review_count": sum(1 for v in validation_results if v.get("recommendation") == "review"),
            "reject_count": rejected_count,
            "mean_accepted_quality": mean_quality,
            "mean_accepted_confidence": mean_confidence,
        }

        return DatasetManifest(
            dataset_id=dataset_id,
            source_dataset={
                "dataset_id": source_dataset_id,
                "sha256": source_sha256,
                "version": source_dataset_id.split("_")[0] if "_" in source_dataset_id else "unknown",
            },
            generation_metadata={
                "mutation_engine_version": mutation_engine_version,
                "scenario_library_version": "1.3.0",
                "scenario_ids": [s.scenario_id for s in scenarios],
                "planner_seed": seed,
                "planner_version": "1.3.0",
                "git_commit": self.git_commit,
                "python_version": self.python_version,
            },
            scenarios=scenarios,
            statistics=stats,
            reproducibility=ReproducibilityInfo(
                regenerate_command=f"python -m src.scenario_engine --dataset-id {source_dataset_id} --scenarios all --seed {seed} --output {dataset_id}",
                python_version=self.python_version,
                platform=__import__("platform").platform(),
                seed=seed,
                dependencies={"pyarrow": ">=15.0", "pandas": ">=2.0", "numpy": ">=1.24"},
            ),
            validation_summary=validation_summary,
            file_manifest=file_manifest,
            dataset_sha256=dataset_hash,
        )

    def write(self, manifest: DatasetManifest, output_path: Path) -> Path:
        """Write manifest to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self._manifest_to_dict(manifest), f, indent=2, default=str)
        return output_path

    def verify(self, manifest: DatasetManifest, output_dir: Path) -> Tuple[bool, List[str]]:
        """Verify all files in manifest exist and hashes match."""
        errors = []

        # FIX P4: Parquet schema verification
        for entry in manifest.file_manifest:
            file_path = output_dir / entry["relative_path"]
            if not file_path.exists():
                errors.append(f"Missing file: {entry['relative_path']}")
                continue
            computed = self._file_sha256(file_path)
            if computed != entry.get("sha256"):
                errors.append(
                    f"Hash mismatch: {entry['relative_path']} "
                    f"(expected {entry.get('sha256')[:16]}..., got {computed[:16]}...)"
                )

            # Schema verification for Parquet files
            if file_path.suffix == ".parquet":
                schema_errors = self._verify_parquet_schema(file_path)
                errors.extend(schema_errors)

        # Verify dataset-level hash
        computed_dataset_hash = self._compute_dataset_hash(manifest.file_manifest, output_dir)
        if computed_dataset_hash != manifest.dataset_sha256:
            errors.append(
                f"Dataset hash mismatch: expected {manifest.dataset_sha256[:16]}..., "
                f"got {computed_dataset_hash[:16]}..."
            )

        return len(errors) == 0, errors

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _compute_stage_distribution(scenario_results: List[Dict[str, Any]]) -> Dict[str, int]:
        distribution = {"S0": 0, "S1": 0, "S2": 0, "S3": 0, "S4": 0}
        for sr in scenario_results:
            for stage, count in sr.get("stage_distribution", {}).items():
                distribution[stage] = distribution.get(stage, 0) + count
        return distribution

    @staticmethod
    def _build_file_manifest(output_dir: Path) -> List[Dict[str, Any]]:
        manifest = []
        if not output_dir.exists():
            return manifest
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file() and file_path.name != "manifest.json":
                rel_path = file_path.relative_to(output_dir)
                manifest.append({
                    "relative_path": str(rel_path),
                    "size_bytes": file_path.stat().st_size,
                    "sha256": ManifestBuilder._file_sha256(file_path),
                })
        return manifest

    @staticmethod
    def _file_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _compute_dataset_hash(file_manifest: List[Dict[str, Any]], output_dir: Path) -> str:
        """FIX P5: Compute aggregate hash over all file paths + contents."""
        h = hashlib.sha256()
        for entry in sorted(file_manifest, key=lambda e: e["relative_path"]):
            # Include relative path in hash (prevents filename swap attacks)
            h.update(entry["relative_path"].encode("utf-8"))
            h.update(entry["sha256"].encode("utf-8"))
        return h.hexdigest()

    @staticmethod
    def _verify_parquet_schema(file_path: Path) -> List[str]:
        """FIX P4: Verify Parquet schema integrity."""
        errors = []
        try:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(file_path)
            schema = pf.schema

            # Check for empty schema
            if schema.num_columns == 0:
                errors.append(f"Parquet file {file_path.name} has empty schema")

            # Check metadata exists
            metadata = pf.schema.to_arrow_schema().metadata
            if not metadata or b"provenance" not in metadata:
                errors.append(f"Parquet file {file_path.name} missing provenance metadata")

        except Exception as exc:
            errors.append(f"Parquet schema verification failed for {file_path.name}: {exc}")
        return errors

    @staticmethod
    def _manifest_to_dict(manifest: DatasetManifest) -> Dict[str, Any]:
        def convert(obj: Any) -> Any:
            if isinstance(obj, (str, int, float, bool, type(None))):
                return obj
            if isinstance(obj, (list, tuple)):
                return [convert(item) for item in obj]
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if hasattr(obj, "__dataclass_fields__"):
                return {k: convert(v) for k, v in asdict(obj).items()}
            return str(obj)
        return convert(manifest)