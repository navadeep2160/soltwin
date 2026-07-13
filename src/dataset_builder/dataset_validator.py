"""SolTwin v9.1 — Dataset Validator
Checks canonical dataset for quality issues BEFORE splitting/exporting.
"""

import logging
from typing import Dict, List, Tuple, Optional
import math

from .canonical_schema import CanonicalRecord

logger = logging.getLogger(__name__)


class DatasetValidator:
    """Validate canonical dataset quality.

    Checks:
    - Missing values (NaN, None, empty)
    - Infinities
    - Label consistency
    - Feature version mismatch
    - Schema compliance
    - Duplicates
    - Temporal ordering
    """

    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or [
            "vote_count", "vote_hash_diversity", "largest_fork_stake_share",
            "validator_participation", "stake_concentration",
            "network_stake_concentration", "empty_slot_rate",
            "consecutive_empty", "vote_to_tx_ratio", "vote_delay_variance",
            "leader_diversity", "leader_failure_rate",
            "nakamoto_33", "nakamoto_66", "stake_gini",
        ]

    def validate(
        self,
        records: List[CanonicalRecord],
        expected_feature_registry_version: Optional[str] = None,
        expected_baseline_id: Optional[str] = None,
    ) -> Tuple[bool, Dict[str, any]]:
        """Validate entire dataset. Returns (pass, report)."""

        issues = []
        warnings = []

        # 1. Empty dataset
        if not records:
            issues.append("Dataset is empty")
            return False, {"pass": False, "issues": issues, "warnings": warnings}

        n = len(records)

        # 2. Temporal ordering
        slots = [r.slot for r in records]
        if slots != sorted(slots):
            issues.append(f"Slots not monotonically ordered")

        # 3. Duplicates
        unique_slots = len(set(slots))
        if unique_slots < n:
            issues.append(f"Duplicate slots: {n - unique_slots} duplicates found")

        # 4. Missing values per feature
        missing_report = {}
        for feature in self.feature_names:
            missing_count = 0
            for r in records:
                val = getattr(r, feature, None)
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    missing_count += 1

            if missing_count > 0:
                missing_pct = missing_count / n * 100
                missing_report[feature] = {"count": missing_count, "pct": round(missing_pct, 2)}

                if missing_pct > 50:
                    issues.append(f"Feature '{feature}': {missing_pct:.1f}% missing")
                elif missing_pct > 5:
                    warnings.append(f"Feature '{feature}': {missing_pct:.1f}% missing")

        # 5. Infinities
        inf_report = {}
        for feature in self.feature_names:
            inf_count = 0
            for r in records:
                val = getattr(r, feature, None)
                if isinstance(val, float) and math.isinf(val):
                    inf_count += 1

            if inf_count > 0:
                inf_report[feature] = inf_count
                issues.append(f"Feature '{feature}': {inf_count} infinite values")

        # 6. Label consistency
        stage_counts = {}
        for r in records:
            stage_counts[r.stage] = stage_counts.get(r.stage, 0) + 1

        # Check: S2+ should have is_anomaly=True
        anomaly_mismatch = sum(
            1 for r in records
            if (r.stage in ("S2", "S3", "S4") and not r.is_anomaly)
            or (r.stage in ("S0", "S1") and r.is_anomaly)
        )
        if anomaly_mismatch > 0:
            issues.append(f"Label inconsistency: {anomaly_mismatch} records with stage/anomaly mismatch")

        # 7. Feature version check
        if expected_feature_registry_version:
            versions = set(r.feature_registry_version for r in records if r.feature_registry_version)
            if versions and expected_feature_registry_version not in versions:
                warnings.append(f"Feature registry version mismatch: expected {expected_feature_registry_version}, found {versions}")

        # 8. Baseline version check
        if expected_baseline_id:
            baseline_ids = set(r.baseline_id for r in records if r.baseline_id)
            if baseline_ids and expected_baseline_id not in baseline_ids:
                warnings.append(f"Baseline ID mismatch: expected {expected_baseline_id}, found {baseline_ids}")

        # 9. Constant features (all same value)
        constant_features = []
        for feature in self.feature_names:
            values = [getattr(r, feature) for r in records if getattr(r, feature) is not None]
            if len(set(values)) == 1 and len(values) > 1:
                constant_features.append(feature)

        if constant_features:
            warnings.append(f"Constant features (no variance): {constant_features}")

        # 10. Slot range
        min_slot = min(slots)
        max_slot = max(slots)

        # Build report
        report = {
            "pass": len(issues) == 0,
            "total_records": n,
            "unique_slots": unique_slots,
            "slot_range": [min_slot, max_slot],
            "stage_distribution": stage_counts,
            "anomaly_count": sum(1 for r in records if r.is_anomaly),
            "healthy_count": sum(1 for r in records if not r.is_anomaly),
            "missing_values": missing_report,
            "infinite_values": inf_report,
            "constant_features": constant_features,
            "issues": issues,
            "warnings": warnings,
            "issue_count": len(issues),
            "warning_count": len(warnings),
        }

        if len(issues) == 0:
            logger.info(f"DatasetValidator: PASS — {n} records, {len(warnings)} warnings")
        else:
            logger.warning(f"DatasetValidator: FAIL — {len(issues)} issues, {len(warnings)} warnings")

        return len(issues) == 0, report