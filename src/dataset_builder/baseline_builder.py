"""SolTwin v9.1 — Baseline Builder (Orchestrator)
Per Bible Stage 5: Computes statistical baselines from reference data.
All fixes applied: NaN mask, honest naming, CV guard, file checksums,
missing features report, quality report, manifest checksum, version consistency.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import yaml

from src.core.models import L1Record

from .baseline_schema import FeatureBaseline, BaselineManifest
from .baseline_statistics import BaselineStatistics
from .baseline_writer import BaselineWriter
from .baseline_loader import BaselineLoader
from .baseline_validator import BaselineValidator

logger = logging.getLogger(__name__)


class BaselineBuilder:
    """Orchestrates baseline creation from L1 records.

    Usage:
        builder = BaselineBuilder("data/baselines", "config/baseline_builder.yaml")
        for l1_record in l1_records:
            builder.add_record(l1_record)
        paths = builder.build_all("baseline_v1.0", "dataset_name", (0, 0))
    """

        # L1 features only — computed directly from L0 raw protocol state.
    # L2 graph-derived features (vote_concentration, fork_entropy, vote_entropy,
    # chain_depth, influence_gini) are computed by L2 slow_engine and tracked
    # separately by L2BaselineBuilder (future implementation).
    FEATURE_EXTRACTORS = {
        # Core vote metrics
        "vote_count": lambda r: float(r.vote_count),
        "vote_hash_diversity": lambda r: float(r.vote_hash_diversity),
        "largest_fork_stake_share": lambda r: float(r.largest_fork_stake_share),
        
        # Participation & stake
        "validator_participation": lambda r: float(r.validator_participation),
        "stake_concentration": lambda r: float(r.stake_concentration),
        "network_stake_concentration": lambda r: float(r.network_stake_concentration),
        
        # Slot health
        "empty_slot_rate": lambda r: float(r.empty_slot_rate),
        "consecutive_empty": lambda r: float(r.consecutive_empty),
        
        # Transaction pressure
        "vote_to_tx_ratio": lambda r: float(r.vote_to_tx_ratio),
        "vote_delay_variance": lambda r: float(r.vote_delay_variance),
        
        # Leader metrics
        "leader_diversity": lambda r: float(r.leader_diversity),
        "leader_failure_rate": lambda r: float(r.leader_failure_rate),
        
        # Decentralization metrics
        "nakamoto_33": lambda r: float(r.nakamoto_33),
        "nakamoto_66": lambda r: float(r.nakamoto_66),
        "stake_gini": lambda r: float(r.stake_gini),
    }

    def __init__(self, output_dir: str = "data/baselines", config_path: str = "config/baseline_builder.yaml"):
        self.output_dir = output_dir
        self.config = self._load_config(config_path)
        self.writer = BaselineWriter(output_dir)

        self._feature_values: Dict[str, List[float]] = {}
        self._feature_slots: Dict[str, List[int]] = {}
        self._slot_range: Tuple[int, int] = (0, 0)
        self._skipped_features: Dict[str, str] = {}

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML."""
        default_config = {
            "rolling_windows": [512, 1024, 4096, 8192, 432000],
            "min_samples": 100,
        }

        path = Path(config_path)
        if path.exists():
            with open(path) as f:
                user_config = yaml.safe_load(f) or {}
                default_config.update(user_config.get("baseline", {}))

        return default_config

    def add_record(self, l1_record: L1Record) -> None:
        """Add a complete L1Record. Extracts all configured features."""
        slot = l1_record.slot

        for feature_name, extractor in self.FEATURE_EXTRACTORS.items():
            try:
                value = extractor(l1_record)

                if feature_name not in self._feature_values:
                    self._feature_values[feature_name] = []
                    self._feature_slots[feature_name] = []

                self._feature_values[feature_name].append(value)
                self._feature_slots[feature_name].append(slot)

            except (AttributeError, TypeError) as e:
                logger.debug(f"Feature {feature_name} not available: {e}")
                continue

        if self._slot_range == (0, 0):
            self._slot_range = (slot, slot)
        else:
            self._slot_range = (min(self._slot_range[0], slot), max(self._slot_range[1], slot))

    def add_records(self, l1_records: List[L1Record]) -> None:
        """Add multiple L1Records."""
        for record in l1_records:
            self.add_record(record)

    def build_feature(self, feature_name: str, baseline_id: str, 
                      reference_dataset: str, epoch_range: Tuple[int, int]) -> Optional[FeatureBaseline]:
        """Build baseline for a single feature."""
        values = self._feature_values.get(feature_name)

        if not values or len(values) < self.config["min_samples"]:
            self._skipped_features[feature_name] = f"insufficient_samples ({len(values) if values else 0})"
            return None

        arr = np.array(values, dtype=np.float64)

        # Core statistics with validation
        stats = BaselineStatistics.compute_all(arr)
        if stats is None:
            self._skipped_features[feature_name] = "invalid_feature (constant or near-zero variance)"
            return None

        # Rolling windows
        rolling_windows = BaselineStatistics.compute_rolling_windows(
            arr, self.config["rolling_windows"]
        )

        # Stationarity proxy (honest naming — NOT ADF)
        lag1_corr, lag1_interp = BaselineStatistics.compute_lag1_autocorrelation(arr)

        # Drift — FIX 3: Includes drift_delta
        drift = BaselineStatistics.compute_drift(arr)

        baseline = FeatureBaseline(
            feature_name=feature_name,
            baseline_id=baseline_id,
            reference_dataset=reference_dataset,
            slot_range=self._slot_range,
            epoch_range=epoch_range,
            total_samples=stats["sample_count"],
            mean=stats["mean"],
            median=stats["median"],
            std=stats["std"],
            variance=stats["variance"],
            min=stats["min"],
            max=stats["max"],
            p01=stats["p01"],
            p05=stats["p05"],
            p10=stats["p10"],
            p25=stats["p25"],
            p50=stats["p50"],
            p75=stats["p75"],
            p90=stats["p90"],
            p95=stats["p95"],
            p99=stats["p99"],
            p999=stats["p999"],
            mad=stats["mad"],
            iqr=stats["iqr"],
            skewness=stats["skewness"],
            kurtosis=stats["kurtosis"],
            cv=stats["cv"],
            outliers_z2=stats["outliers_z2"],
            outliers_z3=stats["outliers_z3"],
            outliers_z4=stats["outliers_z4"],
            distribution_shape=stats["distribution_shape"],
            lag1_autocorrelation=lag1_corr,
            autocorrelation_interpretation=lag1_interp,
            mean_first_quartile=drift["mean_first_quartile"],
            mean_last_quartile=drift["mean_last_quartile"],
            drift_ratio=drift["drift_ratio"],
            drift_delta=drift["drift_delta"],
            rolling_windows=rolling_windows,
        )

        self.writer.write_feature_baseline(baseline)
        return baseline

    def build_all(self, baseline_id: str, reference_dataset: str,
                  epoch_range: Tuple[int, int]) -> List[Path]:
        """Build baselines for all features with sufficient data."""
        baselines = []

        for feature_name in self.FEATURE_EXTRACTORS.keys():
            baseline = self.build_feature(feature_name, baseline_id, reference_dataset, epoch_range)
            if baseline:
                baselines.append(baseline)

        if not baselines:
            logger.warning("BaselineBuilder: no baselines built")
            return []

        # FIX 8: Write missing features report
        if self._skipped_features:
            logger.info("BaselineBuilder: skipped features:")
            for feat, reason in self._skipped_features.items():
                logger.info(f"  {feat}: {reason}")

            missing_path = Path(self.output_dir) / baseline_id / "missing_features.json"
            with open(missing_path, 'w') as f:
                json.dump({
                    "baseline_id": baseline_id,
                    "total_attempted": len(self.FEATURE_EXTRACTORS),
                    "total_skipped": len(self._skipped_features),
                    "skipped": self._skipped_features,
                }, f, indent=2)

        # Summary CSV
        self.writer.write_summary_csv(baseline_id, baselines)

        # Correlation matrix
        feature_arrays = {
            name: np.array(self._feature_values[name], dtype=np.float64)
            for name in self._feature_values.keys()
            if name in self._feature_values and len(self._feature_values[name]) >= self.config["min_samples"]
        }

        if len(feature_arrays) >= 2:
            corr_matrix = BaselineStatistics.compute_correlation_matrix(feature_arrays)
            corr_path = Path(self.output_dir) / baseline_id / "correlation_matrix.json"
            with open(corr_path, 'w') as f:
                json.dump(corr_matrix, f, indent=2)

            # FIX 6: Top correlations report (>0.9 or <-0.9)
            top_correlations = []
            threshold = 0.9
            for name_i, corrs in corr_matrix.items():
                for name_j, corr in corrs.items():
                    if name_i < name_j and abs(corr) >= threshold:
                        top_correlations.append({
                            "feature_a": name_i,
                            "feature_b": name_j,
                            "correlation": round(corr, 4),
                            "relationship": "strong_positive" if corr > 0 else "strong_negative",
                        })

            top_corr_path = Path(self.output_dir) / baseline_id / "top_correlations.json"
            with open(top_corr_path, 'w') as f:
                json.dump({
                    "threshold": threshold,
                    "count": len(top_correlations),
                    "pairs": top_correlations,
                }, f, indent=2)

        # FIX 9: Quality report
        quality = {
            "baseline_id": baseline_id,
            "total_features": len(baselines),
            "slot_range": list(self._slot_range),
            "features": {},
        }

        for b in baselines:
            quality["features"][b.feature_name] = {
                "samples": b.total_samples,
                "stationary_proxy": b.autocorrelation_interpretation or "unknown",
                "drift_ratio": round(b.drift_ratio, 4) if b.drift_ratio else None,
                "drift_delta": round(b.drift_delta, 6) if b.drift_delta else None,
                "cv": round(b.cv, 4) if b.cv else None,
                "distribution_shape": b.distribution_shape,
                "outliers_z3": b.outliers_z3,
                "recommendation": "GOOD" if b.cv and b.cv < 0.5 and b.outliers_z3 < b.total_samples * 0.01 else "REVIEW",
            }

        quality_path = Path(self.output_dir) / baseline_id / "quality.json"
        with open(quality_path, 'w') as f:
            json.dump(quality, f, indent=2)

        logger.info(f"BaselineBuilder: wrote quality report to {quality_path}")

        # FIX 10: Manifest checksum from all files
        baseline_dir = Path(self.output_dir) / baseline_id
        all_checksums = []
        for f in sorted(baseline_dir.iterdir()):
            if f.is_file():
                with open(f, 'rb') as fh:
                    all_checksums.append(hashlib.sha256(fh.read()).hexdigest())

        manifest_checksum = f"sha256:{hashlib.sha256(''.join(all_checksums).encode()).hexdigest()}"

        # Manifest
        manifest = BaselineManifest(
            baseline_id=baseline_id,
            reference_dataset=reference_dataset,
            epoch_range=epoch_range,
            slot_range=self._slot_range,
            total_features=len(baselines),
            feature_names=[b.feature_name for b in baselines],
            checksum=manifest_checksum,
        )
        self.writer.write_manifest(manifest)

        logger.info(f"BaselineBuilder: built {len(baselines)} baselines in {self.output_dir}/{baseline_id}")
        return [Path(self.output_dir) / baseline_id / f"{b.feature_name}.json" for b in baselines]

    def validate(self, baseline_id: str) -> Tuple[bool, Dict[str, List[str]]]:
        """Validate a baseline directory."""
        validator = BaselineValidator()
        return validator.validate_baseline_directory(baseline_id, self.output_dir)