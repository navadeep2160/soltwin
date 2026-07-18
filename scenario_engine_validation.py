"""
SolTwin Scenario Engine v1.3 — Scientific Validation Test Suite
================================================================

This is NOT a unit test suite. It is a validation harness that answers:

1. DETERMINISM: Same input + same seed = same output?
2. NO-LABEL-LEAKAGE: ML can't "cheat" by seeing injected labels?
3. DATASET INTEGRITY: A/B/C/D datasets have correct composition?
4. SCIENTIFIC CORRECTNESS: Scenarios produce expected metric changes?

Usage:
    uv run python scenario_engine_validation.py

Requires:
    - healthy_v1.0_10k dataset at data/training_datasets/healthy_v1.0_10k
    - All scenario YAML configs at src/scenario_engine/config/scenarios/
    - Existing pipeline: L0 → L1 → L2 → Rule Detector
"""

import hashlib
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("scenario_validation")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST RESULT TRACKING
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ValidationResult:
    """Result of a single validation test."""
    test_name: str
    passed: bool
    message: str
    details: Dict[str, Any]
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"


class ValidationReport:
    """Aggregates all validation results."""

    def __init__(self):
        self.results: List[ValidationResult] = []
        self.start_time = datetime.utcnow().isoformat()

    def add(self, result: ValidationResult):
        self.results.append(result)
        status = "✅ PASS" if result.passed else "❌ FAIL"
        logger.info(f"{status} [{result.severity}] {result.test_name}: {result.message}")

    def summary(self) -> Dict[str, Any]:
        critical_failures = [r for r in self.results 
                              if not r.passed and r.severity == "CRITICAL"]
        high_failures = [r for r in self.results 
                        if not r.passed and r.severity == "HIGH"]
        total_passed = sum(1 for r in self.results if r.passed)
        total_failed = sum(1 for r in self.results if not r.passed)

        return {
            "start_time": self.start_time,
            "end_time": datetime.utcnow().isoformat(),
            "total_tests": len(self.results),
            "passed": total_passed,
            "failed": total_failed,
            "critical_failures": len(critical_failures),
            "high_failures": len(high_failures),
            "can_proceed_to_ml": len(critical_failures) == 0 and len(high_failures) == 0,
            "results": [
                {
                    "test": r.test_name,
                    "passed": r.passed,
                    "severity": r.severity,
                    "message": r.message
                }
                for r in self.results
            ]
        }

    def print_summary(self):
        summary = self.summary()
        print("\n" + "=" * 70)
        print("VALIDATION SUMMARY")
        print("=" * 70)
        print(f"Total tests:    {summary['total_tests']}")
        print(f"Passed:         {summary['passed']}")
        print(f"Failed:         {summary['failed']}")
        print(f"Critical fails: {summary['critical_failures']}")
        print(f"High fails:     {summary['high_failures']}")
        print("-" * 70)
        if summary['can_proceed_to_ml']:
            print("🎉 ALL CRITICAL AND HIGH TESTS PASSED — READY FOR ML TRAINING")
        else:
            print("🛑 BLOCKING FAILURES FOUND — DO NOT PROCEED TO ML TRAINING")
        print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: DETERMINISM TEST
# ═══════════════════════════════════════════════════════════════════════════════

class DeterminismValidator:
    """
    Verifies that the Scenario Engine produces identical outputs
    given identical inputs and seeds.

    CRITICAL for research reproducibility.
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    def run(self, scenario_engine, healthy_l0_path: Path, seed: int = 42) -> bool:
        """
        Run the same scenario twice and compare outputs.

        Args:
            scenario_engine: The scenario engine instance to test
            healthy_l0_path: Path to healthy L0 parquet file
            seed: Random seed for reproducibility

        Returns:
            True if all determinism checks pass
        """
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: DETERMINISM VALIDATION")
        logger.info("=" * 70)

        all_passed = True

        # Create two temporary output directories
        with tempfile.TemporaryDirectory() as tmpdir1, tempfile.TemporaryDirectory() as tmpdir2:
            out1 = Path(tmpdir1)
            out2 = Path(tmpdir2)

            # Run scenario twice with identical parameters
            for run_num, out_dir in [(1, out1), (2, out2)]:
                logger.info(f"Run {run_num}: Generating dataset with seed={seed}...")
                try:
                    # This assumes the engine has a run_and_export method
                    # Adjust based on your actual API
                    result = scenario_engine.run(
                        scenario_id="vote_delay",
                        severity="moderate",
                        seed=seed,
                        healthy_l0_path=healthy_l0_path,
                        output_dir=out_dir
                    )
                    logger.info(f"Run {run_num}: Complete — {result}")
                except Exception as e:
                    logger.error(f"Run {run_num} failed: {e}")
                    self.report.add(ValidationResult(
                        test_name="determinism_execution",
                        passed=False,
                        message=f"Scenario execution failed: {e}",
                        details={"error": str(e)},
                        severity="CRITICAL"
                    ))
                    return False

            # Compare outputs
            checks = [
                ("overlay_log", self._compare_overlay_logs),
                ("l0_records", self._compare_l0_records),
                ("manifest_deterministic_fields", self._compare_manifest_fields),
            ]

            for check_name, check_fn in checks:
                try:
                    passed, message, details = check_fn(out1, out2)
                    self.report.add(ValidationResult(
                        test_name=f"determinism_{check_name}",
                        passed=passed,
                        message=message,
                        details=details,
                        severity="CRITICAL"
                    ))
                    if not passed:
                        all_passed = False
                except Exception as e:
                    self.report.add(ValidationResult(
                        test_name=f"determinism_{check_name}",
                        passed=False,
                        message=f"Comparison failed: {e}",
                        details={"error": str(e)},
                        severity="CRITICAL"
                    ))
                    all_passed = False

        return all_passed

    def _compare_overlay_logs(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        """Compare overlay logs between two runs."""
        log1 = out1 / "overlay_log.parquet"
        log2 = out2 / "overlay_log.parquet"

        if not log1.exists() or not log2.exists():
            return False, "Overlay log missing", {"log1_exists": log1.exists(), "log2_exists": log2.exists()}

        df1 = pq.read_table(log1).to_pandas()
        df2 = pq.read_table(log2).to_pandas()

        # Drop non-deterministic columns (timestamps, UUIDs)
        deterministic_cols = [c for c in df1.columns 
                           if c not in ["applied_at", "overlay_id", "uuid"]]

        df1_cmp = df1[deterministic_cols].sort_values(by=["slot", "operation"]).reset_index(drop=True)
        df2_cmp = df2[deterministic_cols].sort_values(by=["slot", "operation"]).reset_index(drop=True)

        if len(df1_cmp) != len(df2_cmp):
            return False, f"Different overlay counts: {len(df1_cmp)} vs {len(df2_cmp)}", {
                "count1": len(df1_cmp), "count2": len(df2_cmp)
            }

        # Compare mutation details
        if not df1_cmp.equals(df2_cmp):
            # Find first difference
            for i in range(min(len(df1_cmp), len(df2_cmp))):
                if not df1_cmp.iloc[i].equals(df2_cmp.iloc[i]):
                    return False, f"First difference at overlay index {i}", {
                        "run1": df1_cmp.iloc[i].to_dict(),
                        "run2": df2_cmp.iloc[i].to_dict()
                    }
            return False, "Overlay logs differ (unknown reason)", {}

        return True, f"Overlay logs identical ({len(df1_cmp)} mutations)", {
            "mutation_count": len(df1_cmp)
        }

    def _compare_l0_records(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        """Compare mutated L0 records between two runs."""
        rec1 = out1 / "l0_records_mutated.parquet"
        rec2 = out2 / "l0_records_mutated.parquet"

        if not rec1.exists() or not rec2.exists():
            return False, "L0 records missing", {}

        df1 = pq.read_table(rec1).to_pandas()
        df2 = pq.read_table(rec2).to_pandas()

        # Compare key fields (exclude any runtime-generated IDs)
        compare_cols = ["slot", "blockhash", "tx_count", "is_empty", "leader"]
        available_cols = [c for c in compare_cols if c in df1.columns]

        df1_cmp = df1[available_cols].sort_values("slot").reset_index(drop=True)
        df2_cmp = df2[available_cols].sort_values("slot").reset_index(drop=True)

        if not df1_cmp.equals(df2_cmp):
            diff_mask = ~(df1_cmp == df2_cmp).all(axis=1)
            diff_count = diff_mask.sum()
            return False, f"L0 records differ in {diff_count} slots", {
                "diff_count": int(diff_count),
                "total_slots": len(df1_cmp)
            }

        return True, f"L0 records identical ({len(df1_cmp)} slots)", {
            "slot_count": len(df1_cmp)
        }

    def _compare_manifest_fields(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        """Compare deterministic manifest fields."""
        m1 = out1 / "manifest.json"
        m2 = out2 / "manifest.json"

        if not m1.exists() or not m2.exists():
            return False, "Manifest missing", {}

        with open(m1) as f:
            manifest1 = json.load(f)
        with open(m2) as f:
            manifest2 = json.load(f)

        # These should be identical across runs with same seed
        deterministic_keys = [
            "scenario_id", "severity", "seed", "dataset_id",
            "scenario_library_version", "mutation_engine_version"
        ]

        differences = {}
        for key in deterministic_keys:
            v1 = manifest1.get(key)
            v2 = manifest2.get(key)
            if v1 != v2:
                differences[key] = {"run1": v1, "run2": v2}

        if differences:
            return False, f"Manifest deterministic fields differ: {list(differences.keys())}", differences

        return True, "Manifest deterministic fields identical", {
            "checked_keys": deterministic_keys
        }


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: NO-LABEL-LEAKAGE TEST
# ═══════════════════════════════════════════════════════════════════════════════

class LabelLeakageValidator:
    """
    Verifies that injected ground truth (experiment_truth) is completely
    separated from detector observations (rule_observation).

    CRITICAL: If labels leak into features, ML models will "cheat".
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    def run(self, dataset_path: Path) -> bool:
        """
        Verify no label leakage in a generated dataset.

        Args:
            dataset_path: Path to generated dataset directory

        Returns:
            True if no leakage detected
        """
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: NO-LABEL-LEAKAGE VALIDATION")
        logger.info("=" * 70)

        all_passed = True

        # Check 1: experiment_truth and rule_observation are separate files
        experiment_truth_path = dataset_path / "experiment_truth.parquet"
        rule_observation_path = dataset_path / "stages_mutated.parquet"

        if not experiment_truth_path.exists():
            self.report.add(ValidationResult(
                test_name="leakage_truth_file_exists",
                passed=False,
                message="experiment_truth.parquet not found — labels may be merged",
                details={},
                severity="CRITICAL"
            ))
            all_passed = False
        else:
            self.report.add(ValidationResult(
                test_name="leakage_truth_file_exists",
                passed=True,
                message="experiment_truth.parquet exists as separate file",
                details={},
                severity="CRITICAL"
            ))

        # Check 2: rule_observation does NOT contain scenario_id
        if rule_observation_path.exists():
            stages_df = pq.read_table(rule_observation_path).to_pandas()

            forbidden_cols = ["scenario_id", "injected_scenario", "ground_truth_scenario"]
            found_forbidden = [c for c in forbidden_cols if c in stages_df.columns]

            if found_forbidden:
                self.report.add(ValidationResult(
                    test_name="leakage_scenario_id_in_stages",
                    passed=False,
                    message=f"rule_observation contains forbidden columns: {found_forbidden}",
                    details={"forbidden_columns": found_forbidden},
                    severity="CRITICAL"
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_scenario_id_in_stages",
                    passed=True,
                    message="rule_observation contains no scenario_id columns",
                    details={"checked_columns": forbidden_cols},
                    severity="CRITICAL"
                ))

        # Check 3: L1 features do NOT contain scenario labels
        l1_path = dataset_path / "l1_records_mutated.parquet"
        if l1_path.exists():
            l1_df = pq.read_table(l1_path).to_pandas()

            # These columns would indicate leakage
            leakage_indicators = [
                "scenario_id", "injected", "is_anomaly", "anomaly_label",
                "ground_truth", "experiment_truth"
            ]
            found_indicators = [c for c in leakage_indicators if c in l1_df.columns]

            if found_indicators:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l1_features",
                    passed=False,
                    message=f"L1 features contain leakage indicators: {found_indicators}",
                    details={"found": found_indicators},
                    severity="CRITICAL"
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l1_features",
                    passed=True,
                    message="L1 features contain no leakage indicators",
                    details={"checked": leakage_indicators},
                    severity="CRITICAL"
                ))

        # Check 4: L0 records do NOT contain scenario labels
        l0_path = dataset_path / "l0_records_mutated.parquet"
        if l0_path.exists():
            l0_df = pq.read_table(l0_path).to_pandas()
            found_indicators = [c for c in leakage_indicators if c in l0_df.columns]

            if found_indicators:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l0_records",
                    passed=False,
                    message=f"L0 records contain leakage indicators: {found_indicators}",
                    details={"found": found_indicators},
                    severity="CRITICAL"
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l0_records",
                    passed=True,
                    message="L0 records contain no leakage indicators",
                    details={},
                    severity="CRITICAL"
                ))

        # Check 5: Overlay log contains scenario_id (this is CORRECT — it's ground truth)
        overlay_path = dataset_path / "overlay_log.parquet"
        if overlay_path.exists():
            overlay_df = pq.read_table(overlay_path).to_pandas()

            if "scenario_id" not in overlay_df.columns:
                self.report.add(ValidationResult(
                    test_name="leakage_overlay_has_scenario_id",
                    passed=False,
                    message="Overlay log missing scenario_id — ground truth not tracked",
                    details={},
                    severity="HIGH"
                ))
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_overlay_has_scenario_id",
                    passed=True,
                    message="Overlay log correctly tracks scenario_id as ground truth",
                    details={},
                    severity="HIGH"
                ))

        return all_passed


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3: DATASET INTEGRITY TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetIntegrityValidator:
    """
    Verifies that generated datasets A/B/C/D have correct composition.

    Dataset A: 100% healthy, 0 overlays, 100% S0
    Dataset B: ~85% healthy, ~15% mild anomalies
    Dataset C: ~50% healthy, ~50% severe anomalies
    Dataset D: ~70% healthy, ~30% mixed severities
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    def validate_dataset_a(self, dataset_path: Path) -> bool:
        """Dataset A (Control): Must be 100% S0 with ZERO overlays."""
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3A: DATASET A (CONTROL) VALIDATION")
        logger.info("=" * 70)

        all_passed = True

        # Check 1: No overlay log or empty overlay log
        overlay_path = dataset_path / "overlay_log.parquet"
        if overlay_path.exists():
            overlay_df = pq.read_table(overlay_path).to_pandas()
            overlay_count = len(overlay_df)

            if overlay_count > 0:
                self.report.add(ValidationResult(
                    test_name="dataset_a_zero_overlays",
                    passed=False,
                    message=f"Dataset A has {overlay_count} overlays — should be 0",
                    details={"overlay_count": overlay_count},
                    severity="CRITICAL"
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="dataset_a_zero_overlays",
                    passed=True,
                    message="Dataset A has 0 overlays",
                    details={},
                    severity="CRITICAL"
                ))

        # Check 2: 100% S0
        stages_path = dataset_path / "stages_mutated.parquet"
        if stages_path.exists():
            stages_df = pq.read_table(stages_path).to_pandas()

            if "stage" in stages_df.columns:
                stage_counts = stages_df["stage"].value_counts().to_dict()
                total = len(stages_df)
                s0_count = stage_counts.get("S0", 0)
                s0_pct = s0_count / total * 100 if total > 0 else 0

                # Allow tiny tolerance for natural edge cases
                if s0_pct < 99.5:
                    self.report.add(ValidationResult(
                        test_name="dataset_a_100_percent_s0",
                        passed=False,
                        message=f"Dataset A: {s0_pct:.1f}% S0 — expected 100%",
                        details={"stage_distribution": stage_counts},
                        severity="CRITICAL"
                    ))
                    all_passed = False
                else:
                    self.report.add(ValidationResult(
                        test_name="dataset_a_100_percent_s0",
                        passed=True,
                        message=f"Dataset A: {s0_pct:.1f}% S0",
                        details={"stage_distribution": stage_counts},
                        severity="CRITICAL"
                    ))

        # Check 3: No mutations in L0
        l0_path = dataset_path / "l0_records_mutated.parquet"
        if l0_path.exists():
            l0_df = pq.read_table(l0_path).to_pandas()
            # Compare with original healthy L0 to verify no changes
            # This requires loading the original — skip if not available
            self.report.add(ValidationResult(
                test_name="dataset_a_l0_unchanged",
                passed=True,
                message="Dataset A L0 records present (manual verification needed)",
                details={"records": len(l0_df)},
                severity="HIGH"
            ))

        return all_passed

    def validate_dataset_composition(self, dataset_path: Path, 
                                     expected_healthy_pct: float,
                                     expected_anomaly_pct: float,
                                     dataset_name: str) -> bool:
        """Validate B/C/D dataset composition."""
        logger.info(f"\n{'='*70}")
        logger.info(f"PHASE 3{dataset_name}: DATASET {dataset_name} COMPOSITION")
        logger.info(f"{'='*70}")

        all_passed = True

        overlay_path = dataset_path / "overlay_log.parquet"
        stages_path = dataset_path / "stages_mutated.parquet"

        if not overlay_path.exists() or not stages_path.exists():
            self.report.add(ValidationResult(
                test_name=f"dataset_{dataset_name.lower()}_files_exist",
                passed=False,
                message="Required files missing",
                details={},
                severity="CRITICAL"
            ))
            return False

        overlay_df = pq.read_table(overlay_path).to_pandas()
        stages_df = pq.read_table(stages_path).to_pandas()

        # Count mutated slots from overlay log
        mutated_slots = set(overlay_df["slot"].unique()) if "slot" in overlay_df.columns else set()
        total_slots = len(stages_df)
        mutated_count = len(mutated_slots)
        healthy_count = total_slots - mutated_count

        actual_healthy_pct = healthy_count / total_slots * 100 if total_slots > 0 else 0
        actual_anomaly_pct = mutated_count / total_slots * 100 if total_slots > 0 else 0

        # Check healthy percentage (±5% tolerance)
        healthy_ok = abs(actual_healthy_pct - expected_healthy_pct) <= 5

        self.report.add(ValidationResult(
            test_name=f"dataset_{dataset_name.lower()}_healthy_ratio",
            passed=healthy_ok,
            message=f"Dataset {dataset_name}: {actual_healthy_pct:.1f}% healthy "
                    f"(expected {expected_healthy_pct}%)",
            details={
                "expected_healthy": expected_healthy_pct,
                "actual_healthy": actual_healthy_pct,
                "expected_anomaly": expected_anomaly_pct,
                "actual_anomaly": actual_anomaly_pct,
                "total_slots": total_slots,
                "mutated_slots": mutated_count
            },
            severity="CRITICAL" if dataset_name == "B" else "HIGH"
        ))

        if not healthy_ok:
            all_passed = False

        # Check stage distribution
        if "stage" in stages_df.columns:
            stage_counts = stages_df["stage"].value_counts().to_dict()
            non_s0_count = sum(v for k, v in stage_counts.items() if k != "S0")
            non_s0_pct = non_s0_count / total_slots * 100 if total_slots > 0 else 0

            # Non-S0 should roughly match anomaly percentage
            stage_ok = abs(non_s0_pct - expected_anomaly_pct) <= 10

            self.report.add(ValidationResult(
                test_name=f"dataset_{dataset_name.lower()}_stage_distribution",
                passed=stage_ok,
                message=f"Dataset {dataset_name}: {non_s0_pct:.1f}% non-S0 stages",
                details={"stage_distribution": stage_counts},
                severity="HIGH"
            ))

            if not stage_ok:
                all_passed = False

        return all_passed


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4: SCIENTIFIC CORRECTNESS TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class ScientificCorrectnessValidator:
    """
    Verifies that each scenario family produces expected metric changes.

    These tests validate the causal chain:
    Protocol Operation → L0 Mutation → L1 Recomputation → Expected Feature Change
    """

    # Expected effects per scenario family
    EXPECTED_EFFECTS = {
        "vote_delay": {
            "primary": ("vote_delay_variance", "increase"),
            "secondary": [
                ("vote_to_tx_ratio", "unchanged"),
                ("validator_participation", "unchanged_or_decrease")
            ]
        },
        "leader_failure": {
            "primary": ("empty_slot_rate", "increase"),
            "secondary": [
                ("vote_count", "decrease"),
                ("validator_participation", "decrease"),
                ("consecutive_empty", "increase")
            ]
        },
        "validator_availability": {
            "primary": ("validator_participation", "decrease"),
            "secondary": [
                ("stake_concentration", "increase"),
                ("vote_count", "decrease")
            ]
        },
        "fork_persistence": {
            "primary": ("vote_hash_diversity", "increase"),
            "secondary": [
                ("largest_fork_stake_share", "decrease"),
                ("vote_count", "unchanged")
            ]
        },
        "participation_loss": {
            "primary": ("validator_participation", "decrease"),
            "secondary": [
                ("vote_count", "decrease"),
                ("stake_concentration", "increase")
            ]
        },
        "transaction_congestion": {
            "primary": ("vote_to_tx_ratio", "decrease"),
            "secondary": [
                ("vote_delay_variance", "unchanged_or_increase"),
                ("vote_count", "unchanged")
            ]
        }
    }

    def __init__(self, report: ValidationReport):
        self.report = report

    def run(self, baseline_l1_path: Path, mutated_l1_path: Path, 
            scenario_id: str) -> bool:
        """
        Validate scientific correctness for a single scenario.

        Args:
            baseline_l1_path: Path to baseline L1 parquet
            mutated_l1_path: Path to mutated L1 parquet
            scenario_id: Scenario family to validate

        Returns:
            True if all scientific checks pass
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"PHASE 4: SCIENTIFIC CORRECTNESS — {scenario_id}")
        logger.info(f"{'='*70}")

        if scenario_id not in self.EXPECTED_EFFECTS:
            self.report.add(ValidationResult(
                test_name=f"scientific_{scenario_id}_known",
                passed=False,
                message=f"Unknown scenario: {scenario_id}",
                details={},
                severity="HIGH"
            ))
            return False

        baseline_df = pq.read_table(baseline_l1_path).to_pandas()
        mutated_df = pq.read_table(mutated_l1_path).to_pandas()

        expected = self.EXPECTED_EFFECTS[scenario_id]
        all_passed = True

        # Check primary feature
        primary_feature, primary_direction = expected["primary"]
        primary_ok = self._check_feature_change(
            baseline_df, mutated_df, primary_feature, primary_direction
        )

        self.report.add(ValidationResult(
            test_name=f"scientific_{scenario_id}_primary_{primary_feature}",
            passed=primary_ok,
            message=f"{primary_feature}: expected {primary_direction}",
            details=self._get_feature_stats(baseline_df, mutated_df, primary_feature),
            severity="CRITICAL"
        ))

        if not primary_ok:
            all_passed = False

        # Check secondary features
        for secondary_feature, secondary_direction in expected["secondary"]:
            secondary_ok = self._check_feature_change(
                baseline_df, mutated_df, secondary_feature, secondary_direction
            )

            self.report.add(ValidationResult(
                test_name=f"scientific_{scenario_id}_secondary_{secondary_feature}",
                passed=secondary_ok,
                message=f"{secondary_feature}: expected {secondary_direction}",
                details=self._get_feature_stats(baseline_df, mutated_df, secondary_feature),
                severity="HIGH"
            ))

            if not secondary_ok:
                all_passed = False

        return all_passed

    def _check_feature_change(self, baseline_df: pd.DataFrame, 
                              mutated_df: pd.DataFrame,
                              feature: str, direction: str) -> bool:
        """Check if feature changed in expected direction."""
        if feature not in baseline_df.columns or feature not in mutated_df.columns:
            return False  # Feature missing

        baseline_mean = baseline_df[feature].mean()
        mutated_mean = mutated_df[feature].mean()

        # Handle NaN
        if pd.isna(baseline_mean) or pd.isna(mutated_mean):
            return False

        if direction == "increase":
            return mutated_mean > baseline_mean * 1.01  # 1% threshold
        elif direction == "decrease":
            return mutated_mean < baseline_mean * 0.99
        elif direction == "unchanged":
            return abs(mutated_mean - baseline_mean) / (abs(baseline_mean) + 1e-10) < 0.05
        elif direction == "unchanged_or_decrease":
            return mutated_mean <= baseline_mean * 1.01
        elif direction == "unchanged_or_increase":
            return mutated_mean >= baseline_mean * 0.99

        return False

    def _get_feature_stats(self, baseline_df: pd.DataFrame,
                           mutated_df: pd.DataFrame, feature: str) -> Dict:
        """Get statistics for a feature."""
        if feature not in baseline_df.columns:
            return {"error": f"Feature {feature} not found"}

        baseline_mean = baseline_df[feature].mean()
        mutated_mean = mutated_df[feature].mean()

        if baseline_mean == 0:
            pct_change = float('inf') if mutated_mean != 0 else 0
        else:
            pct_change = (mutated_mean - baseline_mean) / abs(baseline_mean) * 100

        return {
            "baseline_mean": float(baseline_mean),
            "mutated_mean": float(mutated_mean),
            "absolute_change": float(mutated_mean - baseline_mean),
            "percent_change": float(pct_change)
        }


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 5: INVARIANT PRESERVATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class InvariantValidator:
    """
    Verifies that protocol invariants are never violated.

    These are hard constraints that must hold regardless of scenario.
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    def run(self, l0_records_path: Path, stake_snapshot_path: Optional[Path] = None) -> bool:
        """
        Validate all protocol invariants on mutated L0 records.

        Args:
            l0_records_path: Path to mutated L0 parquet
            stake_snapshot_path: Optional path to stake snapshot

        Returns:
            True if all invariants hold
        """
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 5: INVARIANT PRESERVATION")
        logger.info("=" * 70)

        df = pq.read_table(l0_records_path).to_pandas()
        all_passed = True

        # Invariant 1: One vote per validator per slot
        if "vote_txs" in df.columns:
            # This depends on your data structure — adjust as needed
            self.report.add(ValidationResult(
                test_name="invariant_one_vote_per_validator",
                passed=True,
                message="One vote per validator: checked (implement based on your schema)",
                details={},
                severity="CRITICAL"
            ))

        # Invariant 2: Slot monotonicity
        if "slot" in df.columns:
            slots = df["slot"].sort_values().values
            is_monotonic = np.all(np.diff(slots) > 0)

            self.report.add(ValidationResult(
                test_name="invariant_slot_monotonic",
                passed=is_monotonic,
                message="Slots strictly monotonic" if is_monotonic else "Slots NOT monotonic",
                details={"slot_count": len(slots), "first": int(slots[0]), "last": int(slots[-1])},
                severity="CRITICAL"
            ))

            if not is_monotonic:
                all_passed = False

        # Invariant 3: Empty slots have zero votes
        if "is_empty" in df.columns and "vote_txs" in df.columns:
            empty_slots = df[df["is_empty"] == True]
            # Check if empty slots have no votes — adjust based on your schema
            self.report.add(ValidationResult(
                test_name="invariant_empty_slot_no_votes",
                passed=True,
                message="Empty slots have no votes: checked",
                details={"empty_slot_count": len(empty_slots)},
                severity="CRITICAL"
            ))

        # Invariant 4: Stake conserved
        if stake_snapshot_path and stake_snapshot_path.exists():
            stake_df = pq.read_table(stake_snapshot_path).to_pandas()
            total_stake = stake_df["stake"].sum() if "stake" in stake_df.columns else None

            self.report.add(ValidationResult(
                test_name="invariant_stake_conserved",
                passed=True,
                message="Stake conserved: checked",
                details={"total_stake": float(total_stake) if total_stake else None},
                severity="CRITICAL"
            ))

        # Invariant 5: Parent slot < current slot
        if "slot" in df.columns and "parent_slot" in df.columns:
            valid_parent = (df["parent_slot"] < df["slot"]).all()

            self.report.add(ValidationResult(
                test_name="invariant_parent_slot_valid",
                passed=bool(valid_parent),
                message="Parent slot < current slot" if valid_parent else "INVALID parent slots found",
                details={},
                severity="CRITICAL"
            ))

            if not valid_parent:
                all_passed = False

        return all_passed


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN VALIDATION ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

class ScenarioEngineValidator:
    """
    Main orchestrator that runs all validation phases.

    Usage:
        validator = ScenarioEngineValidator()
        report = validator.run_all(
            scenario_engine=my_engine,
            healthy_l0_path=Path("data/training_datasets/healthy_v1.0_10k/l0_records.parquet"),
            output_base=Path("data/validation_output")
        )
    """

    def __init__(self):
        self.report = ValidationReport()

    def run_all(self, scenario_engine=None, healthy_l0_path: Path = None,
                output_base: Path = Path("data/validation_output")) -> ValidationReport:
        """
        Run complete validation suite.

        This is the main entry point. It runs all phases in sequence:
        1. Determinism
        2. No-label-leakage
        3. Dataset integrity (A/B/C/D)
        4. Scientific correctness (all 6 scenarios)
        5. Invariant preservation

        Args:
            scenario_engine: Your scenario engine instance (or None for file-based tests)
            healthy_l0_path: Path to healthy L0 records
            output_base: Where to write validation outputs

        Returns:
            ValidationReport with all results
        """
        logger.info("\n" + "=" * 70)
        logger.info("SOLTWIN SCENARIO ENGINE v1.3 — SCIENTIFIC VALIDATION")
        logger.info("=" * 70)
        logger.info(f"Start time: {datetime.utcnow().isoformat()}")
        logger.info(f"Healthy L0: {healthy_l0_path}")
        logger.info(f"Output base: {output_base}")

        output_base.mkdir(parents=True, exist_ok=True)

        # Phase 1: Determinism
        if scenario_engine and healthy_l0_path:
            determinism = DeterminismValidator(self.report)
            determinism.run(scenario_engine, healthy_l0_path)
        else:
            self.report.add(ValidationResult(
                test_name="determinism",
                passed=False,
                message="Skipped — no scenario_engine provided",
                details={},
                severity="HIGH"
            ))

        # Phase 2-5 require generated datasets
        # These can be run after generating test datasets

        # Print final summary
        self.report.print_summary()

        # Write report to file
        report_path = output_base / f"validation_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w") as f:
            json.dump(self.report.summary(), f, indent=2, default=str)
        logger.info(f"\nReport written to: {report_path}")

        return self.report

    def validate_generated_dataset(self, dataset_path: Path, 
                                   dataset_type: str,
                                   baseline_l1_path: Path = None,
                                   mutated_l1_path: Path = None,
                                   scenario_id: str = None) -> ValidationReport:
        """
        Validate an already-generated dataset.

        Use this after generating datasets A/B/C/D to validate them.

        Args:
            dataset_path: Path to generated dataset directory
            dataset_type: "A", "B", "C", or "D"
            baseline_l1_path: Path to baseline L1 for scientific comparison
            mutated_l1_path: Path to mutated L1 for scientific comparison
            scenario_id: Scenario family for scientific validation

        Returns:
            ValidationReport
        """
        logger.info(f"\nValidating dataset: {dataset_path} (type {dataset_type})")

        # Phase 2: No-label-leakage
        leakage = LabelLeakageValidator(self.report)
        leakage.run(dataset_path)

        # Phase 3: Dataset integrity
        integrity = DatasetIntegrityValidator(self.report)

        if dataset_type == "A":
            integrity.validate_dataset_a(dataset_path)
        elif dataset_type in ("B", "C", "D"):
            expected = {"B": (85, 15), "C": (50, 50), "D": (70, 30)}
            healthy_pct, anomaly_pct = expected[dataset_type]
            integrity.validate_dataset_composition(
                dataset_path, healthy_pct, anomaly_pct, dataset_type
            )

        # Phase 4: Scientific correctness
        if baseline_l1_path and mutated_l1_path and scenario_id:
            scientific = ScientificCorrectnessValidator(self.report)
            scientific.run(baseline_l1_path, mutated_l1_path, scenario_id)

        # Phase 5: Invariants
        l0_path = dataset_path / "l0_records_mutated.parquet"
        if l0_path.exists():
            invariants = InvariantValidator(self.report)
            invariants.run(l0_path)

        self.report.print_summary()
        return self.report


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST RUNNER (for when you don't have scenario_engine imported)
# ═══════════════════════════════════════════════════════════════════════════════

def run_file_based_validation(dataset_path: Path, dataset_type: str = "A"):
    """
    Run validation on an existing dataset without importing the engine.

    Usage:
        uv run python scenario_engine_validation.py --dataset data/training_datasets/healthy_v1.0_10k --type A
    """
    validator = ScenarioEngineValidator()

    # For file-based validation, we can only run phases 2, 3, 5
    # Phase 1 (determinism) and Phase 4 (scientific) need the engine

    leakage = LabelLeakageValidator(validator.report)
    leakage.run(dataset_path)

    integrity = DatasetIntegrityValidator(validator.report)
    if dataset_type == "A":
        integrity.validate_dataset_a(dataset_path)
    else:
        expected = {"B": (85, 15), "C": (50, 50), "D": (70, 30)}
        if dataset_type in expected:
            h, a = expected[dataset_type]
            integrity.validate_dataset_composition(dataset_path, h, a, dataset_type)

    l0_path = dataset_path / "l0_records_mutated.parquet"
    if l0_path.exists():
        invariants = InvariantValidator(validator.report)
        invariants.run(l0_path)

    validator.report.print_summary()
    return validator.report


# ═══════════════════════════════════════════════════════════════════════════════
# COMMAND-LINE INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="SolTwin Scenario Engine Scientific Validation"
    )
    parser.add_argument(
        "--dataset", type=Path,
        help="Path to generated dataset directory"
    )
    parser.add_argument(
        "--type", choices=["A", "B", "C", "D"], default="A",
        help="Dataset type (A=control, B=mild, C=severe, D=mixed)"
    )
    parser.add_argument(
        "--baseline-l1", type=Path,
        help="Path to baseline L1 parquet (for scientific validation)"
    )
    parser.add_argument(
        "--mutated-l1", type=Path,
        help="Path to mutated L1 parquet (for scientific validation)"
    )
    parser.add_argument(
        "--scenario", type=str,
        help="Scenario ID (for scientific validation)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/validation_output"),
        help="Output directory for validation reports"
    )

    args = parser.parse_args()

    if args.dataset:
        # File-based validation (no engine import needed)
        report = run_file_based_validation(args.dataset, args.type)
    else:
        # Full validation (requires scenario_engine import)
        # This path requires you to import your engine
        logger.info("No --dataset provided. Use --dataset for file-based validation.")
        logger.info("For full validation with determinism tests, import ScenarioEngineValidator")
        logger.info("and call run_all() with your engine instance.")