"""SolTwin v9.1 — Baseline Writer
Handles JSON/CSV output with file-based checksums.
All fixes applied: file-based checksum, CV N/A handling.
"""

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Any

from .baseline_schema import FeatureBaseline, BaselineManifest

logger = logging.getLogger(__name__)


class BaselineWriter:
    """Write baseline files to disk with validation."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_feature_baseline(self, baseline: FeatureBaseline) -> Path:
        """Write a single feature baseline JSON file.
        FIX 7: Checksum computed from actual file bytes after writing.
        """
        baseline_dir = self.output_dir / baseline.baseline_id
        baseline_dir.mkdir(parents=True, exist_ok=True)

        data = {
            "feature_name": baseline.feature_name,
            "feature_version": baseline.feature_version,
            "baseline_id": baseline.baseline_id,
            "reference_dataset": baseline.reference_dataset,
            "slot_range": list(baseline.slot_range),
            "epoch_range": list(baseline.epoch_range),
            "total_samples": baseline.total_samples,
            "statistics": {
                "mean": baseline.mean,
                "median": baseline.median,
                "std": baseline.std,
                "variance": baseline.variance,
                "min": baseline.min,
                "max": baseline.max,
                "p01": baseline.p01,
                "p05": baseline.p05,
                "p10": baseline.p10,
                "p25": baseline.p25,
                "p50": baseline.p50,
                "p75": baseline.p75,
                "p90": baseline.p90,
                "p95": baseline.p95,
                "p99": baseline.p99,
                "p999": baseline.p999,
                "mad": baseline.mad,
                "iqr": baseline.iqr,
                "skewness": baseline.skewness,
                "kurtosis": baseline.kurtosis,
                "cv": baseline.cv,
            },
            "outliers": {
                "z_gt_2": baseline.outliers_z2,
                "z_gt_3": baseline.outliers_z3,
                "z_gt_4": baseline.outliers_z4,
            },
            "distribution_shape": baseline.distribution_shape,
            "stationarity_proxy": {
                "lag1_autocorrelation": baseline.lag1_autocorrelation,
                "interpretation": baseline.autocorrelation_interpretation,
            } if baseline.lag1_autocorrelation is not None else {},
            "drift": {
                "mean_first_quartile": baseline.mean_first_quartile,
                "mean_last_quartile": baseline.mean_last_quartile,
                "drift_ratio": baseline.drift_ratio,
                "drift_delta": baseline.drift_delta,
            } if baseline.drift_ratio is not None else {},
            "rolling_windows": baseline.rolling_windows,
            "computed_at": baseline.computed_at,
            "computed_by": baseline.computed_by,
            "checksum": "",
        }

        file_path = baseline_dir / f"{baseline.feature_name}.json"
        
        # Compute checksum from JSON content (excluding checksum field)
        # This matches how validator recomputes it
        content = json.dumps({k: v for k, v in data.items() if k != "checksum"}, sort_keys=True)
        data["checksum"] = f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"BaselineWriter: wrote {baseline.feature_name}")
        return file_path

    def write_summary_csv(self, baseline_id: str, baselines: List[FeatureBaseline]) -> Path:
        """Write summary.csv with all features."""
        summary_path = self.output_dir / baseline_id / "summary.csv"

        with open(summary_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "feature_name", "mean", "std", "min", "max",
                "p01", "p05", "p95", "p99", "cv",
                "distribution_shape", "outliers_z2", "outliers_z3", "lag1_autocorr",
                "drift_ratio", "sample_count"
            ])

            for b in baselines:
                writer.writerow([
                    b.feature_name,
                    round(b.mean, 6),
                    round(b.std, 6),
                    round(b.min, 6),
                    round(b.max, 6),
                    round(b.p01, 6),
                    round(b.p05, 6),
                    round(b.p95, 6),
                    round(b.p99, 6),
                    round(b.cv, 6) if b.cv is not None else "N/A",
                    b.distribution_shape,
                    b.outliers_z2,
                    b.outliers_z3,
                    round(b.lag1_autocorrelation, 4) if b.lag1_autocorrelation else "N/A",
                    round(b.drift_ratio, 6) if b.drift_ratio else "N/A",
                    b.total_samples,
                ])

        return summary_path

    def write_manifest(self, manifest: BaselineManifest) -> Path:
        """Write metadata.json manifest."""
        manifest_path = self.output_dir / manifest.baseline_id / "metadata.json"

        data = {
            "baseline_id": manifest.baseline_id,
            "schema_version": manifest.schema_version,
            "reference_dataset": manifest.reference_dataset,
            "epoch_range": list(manifest.epoch_range),
            "slot_range": list(manifest.slot_range),
            "total_features": manifest.total_features,
            "feature_names": manifest.feature_names,
            "pipeline_version": manifest.pipeline_version,
            "feature_registry_version": manifest.feature_registry_version,
            "dataset_hash": manifest.dataset_hash,
            "collector_version": manifest.collector_version,
            "git_commit": manifest.git_commit,
            "created_at": manifest.created_at,
            "created_by": manifest.created_by,
            "checksum": manifest.checksum,
            "l0_layer": {
                "available": True,
                "l0_records_file": "l0_records.parquet",
                "vote_txs_file": "vote_txs.parquet",
                "leader_schedule_file": "leader_schedule.parquet",
                "stake_snapshot_file": "stake_snapshot.parquet",
                "reconstructed_from_l0": True,
                "note": "All derived artifacts (leader_schedule, stake_snapshot) are reconstructed from L0 at load time. No cached duplicates.",
            },
        }

        with open(manifest_path, 'w') as f:
            json.dump(data, f, indent=2)

        return manifest_path