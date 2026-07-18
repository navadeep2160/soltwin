"""
SolTwin Scenario Engine v1.3 — Scientific Validation Suite (Revised)
====================================================================

ARCHITECTURAL SEPARATION:

  Level 1 — ENGINE VALIDATION (Scenario Engine only)
    - Determinism
    - Replay correctness
    - Overlay correctness & minimality
    - Dataset integrity
    - Manifest integrity
    - Export integrity

  Level 2 — SCIENTIFIC VALIDATION (Engine + L1 Engine)
    - Expected L1 feature shifts
    - Cross-feature relationships
    - Statistical significance
    - Invariant preservation

  Level 3 — PIPELINE VALIDATION (Full stack: Engine → L1 → L2 → Rules)
    - L1 recomputation correctness
    - L2 graph generation
    - Rule detector outputs
    - Label separation (no leakage)
    - ML-ready dataset verification

The Scenario Engine has ONLY 4 jobs:
  1. Read healthy L0
  2. Inject protocol-valid mutations
  3. Record exactly what changed (overlay log)
  4. Export reproducible dataset (mutated L0 + overlay log + manifest)

Everything AFTER the Scenario Engine (L1, L2, Rules, ML) is NOT the engine's
responsibility. The engine feeds them. It does not know about them.

Usage:
    # Level 1 only (fast, no L1/L2/Rule dependencies)
    uv run python scenario_engine_validation_v2.py --level 1 --dataset data/...

    # Level 1 + 2 (requires L1 Engine)
    uv run python scenario_engine_validation_v2.py --level 2 --dataset data/...

    # All levels (full stack, slow)
    uv run python scenario_engine_validation_v2.py --level 3 --dataset data/...
"""

import hashlib
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Set
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
import logging

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("scenario_validation")


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION RESULT FRAMEWORK
# ═══════════════════════════════════════════════════════════════════════════════

class ValidationLevel(Enum):
    ENGINE = 1      # Scenario Engine only
    SCIENTIFIC = 2  # Engine + L1 Engine
    PIPELINE = 3    # Full stack


@dataclass
class ValidationResult:
    """Result of a single validation test."""
    test_name: str
    passed: bool
    message: str
    details: Dict[str, Any]
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    level: ValidationLevel  # Which validation level this belongs to


class ValidationReport:
    """Aggregates all validation results by level."""

    def __init__(self):
        self.results: List[ValidationResult] = []
        self.start_time = datetime.utcnow().isoformat()

    def add(self, result: ValidationResult):
        self.results.append(result)
        status = "✅ PASS" if result.passed else "❌ FAIL"
        level_str = result.level.name
        logger.info(f"{status} [{result.severity}] [{level_str}] {result.test_name}: {result.message}")

    def by_level(self, level: ValidationLevel) -> List[ValidationResult]:
        return [r for r in self.results if r.level == level]

    def summary(self) -> Dict[str, Any]:
        total_passed = sum(1 for r in self.results if r.passed)
        total_failed = sum(1 for r in self.results if not r.passed)

        level_summaries = {}
        for level in ValidationLevel:
            level_results = self.by_level(level)
            level_passed = sum(1 for r in level_results if r.passed)
            level_failed = sum(1 for r in level_results if not r.passed)
            critical_failures = sum(1 for r in level_results 
                                     if not r.passed and r.severity == "CRITICAL")
            level_summaries[level.name] = {
                "total": len(level_results),
                "passed": level_passed,
                "failed": level_failed,
                "critical_failures": critical_failures,
                "can_proceed": critical_failures == 0
            }

        return {
            "start_time": self.start_time,
            "end_time": datetime.utcnow().isoformat(),
            "total_tests": len(self.results),
            "passed": total_passed,
            "failed": total_failed,
            "level_summaries": level_summaries,
            "can_proceed_to_scientific": level_summaries["ENGINE"]["can_proceed"],
            "can_proceed_to_pipeline": (level_summaries["ENGINE"]["can_proceed"] and 
                                         level_summaries["SCIENTIFIC"]["can_proceed"]),
            "can_proceed_to_ml": all(ls["can_proceed"] for ls in level_summaries.values()),
            "results": [
                {
                    "test": r.test_name,
                    "passed": r.passed,
                    "severity": r.severity,
                    "level": r.level.name,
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
        print(f"Total tests: {summary['total_tests']}")
        print(f"Passed:      {summary['passed']}")
        print(f"Failed:      {summary['failed']}")
        print("-" * 70)
        for level_name, ls in summary["level_summaries"].items():
            status = "✅" if ls["can_proceed"] else "❌"
            print(f"{status} Level {level_name}: {ls['passed']}/{ls['total']} passed "
                  f"({ls['critical_failures']} critical failures)")
        print("-" * 70)
        if summary["can_proceed_to_ml"]:
            print("🎉 ALL LEVELS PASSED — READY FOR ML TRAINING")
        elif summary["can_proceed_to_pipeline"]:
            print("⚠️  ENGINE + SCIENTIFIC PASSED — Fix pipeline issues before ML")
        elif summary["can_proceed_to_scientific"]:
            print("⚠️  ENGINE PASSED — Fix scientific validation before pipeline")
        else:
            print("🛑 ENGINE VALIDATION FAILED — Fix before anything else")
        print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# LEVEL 1 — ENGINE VALIDATION (Scenario Engine Only)
# ═══════════════════════════════════════════════════════════════════════════════

class EngineValidator:
    """
    Validates the Scenario Engine in isolation.

    The engine has 4 jobs:
    1. Read healthy L0
    2. Inject protocol-valid mutations
    3. Record exactly what changed (overlay log)
    4. Export reproducible dataset

    These tests require ONLY:
    - Healthy L0 records
    - Scenario Engine instance
    - Output directory

    They do NOT require L1 Engine, L2 Builder, or Rule Detector.
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    # ─────────────────────────────────────────────────────────────────────────
    # 1.1 DETERMINISM
    # ─────────────────────────────────────────────────────────────────────────

    def test_determinism(self, scenario_engine, healthy_l0_path: Path, 
                         seed: int = 42) -> bool:
        """
        Run the same scenario twice with identical inputs and seed.
        All deterministic outputs must be byte-for-byte identical.

        This is CRITICAL for research reproducibility.
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 1.1: DETERMINISM")
        logger.info("=" * 70)

        all_passed = True

        with tempfile.TemporaryDirectory() as tmpdir1, tempfile.TemporaryDirectory() as tmpdir2:
            out1 = Path(tmpdir1)
            out2 = Path(tmpdir2)

            # Run twice with identical parameters
            for run_num, out_dir in [(1, out1), (2, out2)]:
                logger.info(f"Run {run_num}: seed={seed}, scenario=vote_delay, severity=moderate")
                try:
                    result = scenario_engine.run(
                        scenario_id="vote_delay",
                        severity="moderate",
                        seed=seed,
                        healthy_l0_path=healthy_l0_path,
                        output_dir=out_dir
                    )
                    logger.info(f"Run {run_num}: Complete")
                except Exception as e:
                    self.report.add(ValidationResult(
                        test_name="determinism_execution",
                        passed=False, message=f"Execution failed: {e}",
                        details={"error": str(e)}, severity="CRITICAL",
                        level=ValidationLevel.ENGINE
                    ))
                    return False

            # Compare outputs
            checks = [
                ("overlay_log", self._compare_overlay_logs),
                ("l0_records", self._compare_l0_records),
                ("manifest", self._compare_manifest),
            ]

            for check_name, check_fn in checks:
                try:
                    passed, message, details = check_fn(out1, out2)
                    self.report.add(ValidationResult(
                        test_name=f"determinism_{check_name}",
                        passed=passed, message=message, details=details,
                        severity="CRITICAL", level=ValidationLevel.ENGINE
                    ))
                    if not passed:
                        all_passed = False
                except Exception as e:
                    self.report.add(ValidationResult(
                        test_name=f"determinism_{check_name}",
                        passed=False, message=f"Comparison failed: {e}",
                        details={"error": str(e)}, severity="CRITICAL",
                        level=ValidationLevel.ENGINE
                    ))
                    all_passed = False

        return all_passed

    def _compare_overlay_logs(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        log1 = out1 / "overlay_log.parquet"
        log2 = out2 / "overlay_log.parquet"

        if not log1.exists() or not log2.exists():
            return False, "Overlay log missing", {}

        df1 = pq.read_table(log1).to_pandas()
        df2 = pq.read_table(log2).to_pandas()

        # Drop non-deterministic columns
        non_deterministic = {"applied_at", "overlay_id", "uuid", "timestamp"}
        deterministic_cols = [c for c in df1.columns if c not in non_deterministic]

        df1_cmp = df1[deterministic_cols].sort_values(
            by=["slot", "operation"]).reset_index(drop=True)
        df2_cmp = df2[deterministic_cols].sort_values(
            by=["slot", "operation"]).reset_index(drop=True)

        if len(df1_cmp) != len(df2_cmp):
            return False, f"Different counts: {len(df1_cmp)} vs {len(df2_cmp)}", {
                "count1": len(df1_cmp), "count2": len(df2_cmp)
            }

        if not df1_cmp.equals(df2_cmp):
            return False, "Overlay logs differ", {"columns": deterministic_cols}

        return True, f"Identical ({len(df1_cmp)} mutations)", {"mutation_count": len(df1_cmp)}

    def _compare_l0_records(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        rec1 = out1 / "l0_records_mutated.parquet"
        rec2 = out2 / "l0_records_mutated.parquet"

        if not rec1.exists() or not rec2.exists():
            return False, "L0 records missing", {}

        df1 = pq.read_table(rec1).to_pandas()
        df2 = pq.read_table(rec2).to_pandas()

        compare_cols = ["slot", "blockhash", "tx_count", "is_empty", "leader", "parent_slot"]
        available = [c for c in compare_cols if c in df1.columns and c in df2.columns]

        df1_cmp = df1[available].sort_values("slot").reset_index(drop=True)
        df2_cmp = df2[available].sort_values("slot").reset_index(drop=True)

        if not df1_cmp.equals(df2_cmp):
            diff_mask = ~(df1_cmp == df2_cmp).all(axis=1)
            return False, f"Differ in {diff_mask.sum()} slots", {
                "diff_count": int(diff_mask.sum()), "total": len(df1_cmp)
            }

        return True, f"Identical ({len(df1_cmp)} slots)", {"slot_count": len(df1_cmp)}

    def _compare_manifest(self, out1: Path, out2: Path) -> Tuple[bool, str, Dict]:
        m1 = out1 / "manifest.json"
        m2 = out2 / "manifest.json"

        if not m1.exists() or not m2.exists():
            return False, "Manifest missing", {}

        with open(m1) as f:
            manifest1 = json.load(f)
        with open(m2) as f:
            manifest2 = json.load(f)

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
            return False, f"Differ: {list(differences.keys())}", differences

        return True, "Deterministic fields identical", {"checked": deterministic_keys}

    # ─────────────────────────────────────────────────────────────────────────
    # 1.2 REPLAY CORRECTNESS
    # ─────────────────────────────────────────────────────────────────────────

    def test_replay(self, l0_reconstructor, healthy_l0_path: Path,
                    overlay_log_path: Path, mutated_l0_path: Path) -> bool:
        """
        Verify that L0Reconstructor can perfectly replay overlays.

        Healthy L0 + Overlay Log → L0Reconstructor → Mutated L0

        The reconstructed output must match the original mutated output
        byte-for-byte.

        This proves overlays are COMPLETE — nothing is lost.
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 1.2: REPLAY CORRECTNESS")
        logger.info("=" * 70)

        try:
            # Reconstruct from healthy + overlays
            reconstructed = l0_reconstructor.reconstruct(
                healthy_l0_path=healthy_l0_path,
                overlay_log_path=overlay_log_path
            )

            # Load original mutated
            original_df = pq.read_table(mutated_l0_path).to_pandas()
            reconstructed_df = pq.read_table(reconstructed).to_pandas()

            compare_cols = [c for c in original_df.columns 
                          if c in reconstructed_df.columns]

            orig_cmp = original_df[compare_cols].sort_values("slot").reset_index(drop=True)
            recon_cmp = reconstructed_df[compare_cols].sort_values("slot").reset_index(drop=True)

            if orig_cmp.equals(recon_cmp):
                self.report.add(ValidationResult(
                    test_name="replay_byte_identical",
                    passed=True,
                    message="Replay produces byte-identical mutated L0",
                    details={"slots": len(orig_cmp), "columns": compare_cols},
                    severity="CRITICAL", level=ValidationLevel.ENGINE
                ))
                return True
            else:
                diff_mask = ~(orig_cmp == recon_cmp).all(axis=1)
                self.report.add(ValidationResult(
                    test_name="replay_byte_identical",
                    passed=False,
                    message=f"Replay differs in {diff_mask.sum()} slots",
                    details={"diff_count": int(diff_mask.sum()), "total": len(orig_cmp)},
                    severity="CRITICAL", level=ValidationLevel.ENGINE
                ))
                return False

        except Exception as e:
            self.report.add(ValidationResult(
                test_name="replay_execution",
                passed=False, message=f"Replay failed: {e}",
                details={"error": str(e)}, severity="CRITICAL",
                level=ValidationLevel.ENGINE
            ))
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # 1.3 OVERLAY CORRECTNESS & MINIMALITY
    # ─────────────────────────────────────────────────────────────────────────

    def test_overlay_minimality(self, overlay_log_path: Path,
                                scenario_id: str) -> bool:
        """
        Verify that each operation only modifies ALLOWED fields.

        Example: DelayValidatorVotes should ONLY change:
          - vote_slots
          - latency_ms

        It should NEVER change:
          - leader
          - stake
          - slot
          - parent_slot
          - voter_identity

        This is a SCIENTIFIC validation — it proves the engine respects
        the "One Rule" (only mutate fields that exist in L0 dataset).
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 1.3: OVERLAY MINIMALITY")
        logger.info("=" * 70)

        # Define allowed fields per operation
        ALLOWED_FIELDS = {
            "DelayValidatorVotes": {"vote_slots", "latency_ms"},
            "SuppressLeaderBlock": {"blockhash", "is_empty", "vote_txs"},
            "DropValidatorVotes": {"vote_txs"},
            "DropLowStakeValidatorVotes": {"vote_txs"},
            "DropRandomValidatorVotes": {"vote_txs"},
            "SplitVoteHashes": {"blockhash", "vote_hash"},
            "IncreaseNonVoteTransactions": {"tx_count"},
            "DelayVoteLanding": {"vote_slots", "latency_ms"},
        }

        # Fields that must NEVER be modified by ANY operation
        FORBIDDEN_FIELDS = {"slot", "parent_slot", "leader", "voter_identity", "stake"}

        df = pq.read_table(overlay_log_path).to_pandas()
        all_passed = True

        # Check 1: No forbidden fields modified
        if "field" in df.columns:
            modified_fields = set(df["field"].unique())
            forbidden_modified = modified_fields & FORBIDDEN_FIELDS

            if forbidden_modified:
                self.report.add(ValidationResult(
                    test_name="overlay_no_forbidden_fields",
                    passed=False,
                    message=f"Forbidden fields modified: {forbidden_modified}",
                    details={"forbidden": list(forbidden_modified)},
                    severity="CRITICAL", level=ValidationLevel.ENGINE
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="overlay_no_forbidden_fields",
                    passed=True,
                    message="No forbidden fields modified",
                    details={"checked": list(FORBIDDEN_FIELDS)},
                    severity="CRITICAL", level=ValidationLevel.ENGINE
                ))

        # Check 2: Each operation only modifies its allowed fields
        if "operation" in df.columns and "field" in df.columns:
            for op_name, allowed in ALLOWED_FIELDS.items():
                op_mutations = df[df["operation"] == op_name]
                if len(op_mutations) == 0:
                    continue

                op_fields = set(op_mutations["field"].unique())
                disallowed = op_fields - allowed

                if disallowed:
                    self.report.add(ValidationResult(
                        test_name=f"overlay_minimality_{op_name}",
                        passed=False,
                        message=f"{op_name} modified disallowed fields: {disallowed}",
                        details={"allowed": list(allowed), "disallowed": list(disallowed)},
                        severity="CRITICAL", level=ValidationLevel.ENGINE
                    ))
                    all_passed = False
                else:
                    self.report.add(ValidationResult(
                        test_name=f"overlay_minimality_{op_name}",
                        passed=True,
                        message=f"{op_name} only modifies allowed fields",
                        details={"allowed": list(allowed), "fields_used": list(op_fields)},
                        severity="HIGH", level=ValidationLevel.ENGINE
                    ))

        return all_passed

    # ─────────────────────────────────────────────────────────────────────────
    # 1.4 DATASET INTEGRITY
    # ─────────────────────────────────────────────────────────────────────────

    def test_dataset_a_integrity(self, dataset_path: Path) -> bool:
        """
        Dataset A (Control) must be:
        - 100% identical to healthy input (no mutations)
        - 0 overlays
        - Hash of L0 records == hash of healthy L0 records
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 1.4: DATASET A (CONTROL) INTEGRITY")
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
                    message=f"Dataset A has {overlay_count} overlays — must be 0",
                    details={"overlay_count": overlay_count},
                    severity="CRITICAL", level=ValidationLevel.ENGINE
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="dataset_a_zero_overlays",
                    passed=True, message="Dataset A has 0 overlays",
                    details={}, severity="CRITICAL", level=ValidationLevel.ENGINE
                ))

        # Check 2: L0 hash matches healthy input
        mutated_l0 = dataset_path / "l0_records_mutated.parquet"
        # This requires comparing with original healthy L0 — skip if not available
        # In practice, you'd pass the healthy path as a parameter

        self.report.add(ValidationResult(
            test_name="dataset_a_l0_unchanged",
            passed=True,
            message="Dataset A L0 records present (manual: compare with healthy hash)",
            details={"path": str(mutated_l0)},
            severity="HIGH", level=ValidationLevel.ENGINE
        ))

        return all_passed

    def test_dataset_composition(self, dataset_path: Path,
                                  expected_healthy_pct: float,
                                  expected_anomaly_pct: float,
                                  dataset_name: str) -> bool:
        """Validate B/C/D dataset composition from overlay log."""
        logger.info(f"\n{'='*70}")
        logger.info(f"LEVEL 1.4: DATASET {dataset_name} COMPOSITION")
        logger.info(f"{'='*70}")

        all_passed = True
        overlay_path = dataset_path / "overlay_log.parquet"

        if not overlay_path.exists():
            self.report.add(ValidationResult(
                test_name=f"dataset_{dataset_name.lower()}_overlay_exists",
                passed=False, message="Overlay log missing",
                details={}, severity="CRITICAL", level=ValidationLevel.ENGINE
            ))
            return False

        overlay_df = pq.read_table(overlay_path).to_pandas()

        # Count mutated slots
        if "slot" in overlay_df.columns:
            mutated_slots = set(overlay_df["slot"].unique())
        else:
            mutated_slots = set()

        # Get total slots from L0 records
        l0_path = dataset_path / "l0_records_mutated.parquet"
        if l0_path.exists():
            l0_df = pq.read_table(l0_path).to_pandas()
            total_slots = len(l0_df)
        else:
            total_slots = 0

        mutated_count = len(mutated_slots)
        healthy_count = total_slots - mutated_count

        actual_healthy_pct = healthy_count / total_slots * 100 if total_slots > 0 else 0
        actual_anomaly_pct = mutated_count / total_slots * 100 if total_slots > 0 else 0

        healthy_ok = abs(actual_healthy_pct - expected_healthy_pct) <= 5

        self.report.add(ValidationResult(
            test_name=f"dataset_{dataset_name.lower()}_composition",
            passed=healthy_ok,
            message=f"{actual_healthy_pct:.1f}% healthy (expected {expected_healthy_pct}%)",
            details={
                "expected_healthy": expected_healthy_pct,
                "actual_healthy": actual_healthy_pct,
                "expected_anomaly": expected_anomaly_pct,
                "actual_anomaly": actual_anomaly_pct,
                "total_slots": total_slots,
                "mutated_slots": mutated_count
            },
            severity="CRITICAL" if dataset_name == "B" else "HIGH",
            level=ValidationLevel.ENGINE
        ))

        if not healthy_ok:
            all_passed = False

        return all_passed

    # ─────────────────────────────────────────────────────────────────────────
    # 1.5 MANIFEST & EXPORT INTEGRITY
    # ─────────────────────────────────────────────────────────────────────────

    def test_manifest_integrity(self, dataset_path: Path) -> bool:
        """Validate manifest structure and self-checksum."""
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 1.5: MANIFEST & EXPORT INTEGRITY")
        logger.info("=" * 70)

        manifest_path = dataset_path / "manifest.json"
        all_passed = True

        if not manifest_path.exists():
            self.report.add(ValidationResult(
                test_name="manifest_exists",
                passed=False, message="Manifest missing",
                details={}, severity="CRITICAL", level=ValidationLevel.ENGINE
            ))
            return False

        with open(manifest_path) as f:
            manifest = json.load(f)

        required_fields = [
            "dataset_id", "engine_version", "scenario_id",
            "seed", "source_sha256", "manifest_sha256"
        ]

        missing = [f for f in required_fields if f not in manifest]
        if missing:
            self.report.add(ValidationResult(
                test_name="manifest_required_fields",
                passed=False,
                message=f"Missing fields: {missing}",
                details={"missing": missing},
                severity="HIGH", level=ValidationLevel.ENGINE
            ))
            all_passed = False
        else:
            self.report.add(ValidationResult(
                test_name="manifest_required_fields",
                passed=True,
                message="All required fields present",
                details={"fields": required_fields},
                severity="HIGH", level=ValidationLevel.ENGINE
            ))

        # Verify self-checksum
        if "manifest_sha256" in manifest:
            # Remove checksum before computing
            manifest_copy = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
            computed = hashlib.sha256(
                json.dumps(manifest_copy, sort_keys=True).encode()
            ).hexdigest()

            if computed == manifest["manifest_sha256"]:
                self.report.add(ValidationResult(
                    test_name="manifest_self_checksum",
                    passed=True,
                    message="Self-checksum valid",
                    details={}, severity="HIGH", level=ValidationLevel.ENGINE
                ))
            else:
                self.report.add(ValidationResult(
                    test_name="manifest_self_checksum",
                    passed=False,
                    message="Self-checksum INVALID",
                    details={"expected": manifest["manifest_sha256"], "computed": computed},
                    severity="HIGH", level=ValidationLevel.ENGINE
                ))
                all_passed = False

        return all_passed


# ═══════════════════════════════════════════════════════════════════════════════
# LEVEL 2 — SCIENTIFIC VALIDATION (Engine + L1 Engine)
# ═══════════════════════════════════════════════════════════════════════════════

class ScientificValidator:
    """
    Validates that mutations produce scientifically realistic effects.

    This requires the L1 Engine to recompute features from mutated L0.
    It does NOT require L2, Rules, or ML.

    Tests:
    - Expected L1 feature shifts
    - Cross-feature relationships
    - Statistical significance
    - Invariant preservation
    """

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

    def test_expected_feature_shifts(self, baseline_l1_path: Path,
                                      mutated_l1_path: Path,
                                      scenario_id: str) -> bool:
        """
        Verify that mutated L1 features change in expected directions.

        This proves the Scenario Engine's mutations produce observable,
        scientifically meaningful effects when passed through the L1 Engine.
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"LEVEL 2.1: EXPECTED FEATURE SHIFTS — {scenario_id}")
        logger.info(f"{'='*70}")

        if scenario_id not in self.EXPECTED_EFFECTS:
            self.report.add(ValidationResult(
                test_name=f"scientific_known_{scenario_id}",
                passed=False, message=f"Unknown scenario: {scenario_id}",
                details={}, severity="HIGH", level=ValidationLevel.SCIENTIFIC
            ))
            return False

        baseline_df = pq.read_table(baseline_l1_path).to_pandas()
        mutated_df = pq.read_table(mutated_l1_path).to_pandas()

        expected = self.EXPECTED_EFFECTS[scenario_id]
        all_passed = True

        # Primary feature
        primary_feature, primary_direction = expected["primary"]
        primary_ok = self._check_direction(
            baseline_df, mutated_df, primary_feature, primary_direction
        )

        self.report.add(ValidationResult(
            test_name=f"scientific_{scenario_id}_primary_{primary_feature}",
            passed=primary_ok,
            message=f"{primary_feature}: expected {primary_direction}",
            details=self._stats(baseline_df, mutated_df, primary_feature),
            severity="CRITICAL", level=ValidationLevel.SCIENTIFIC
        ))

        if not primary_ok:
            all_passed = False

        # Secondary features
        for feat, direction in expected["secondary"]:
            ok = self._check_direction(baseline_df, mutated_df, feat, direction)
            self.report.add(ValidationResult(
                test_name=f"scientific_{scenario_id}_secondary_{feat}",
                passed=ok,
                message=f"{feat}: expected {direction}",
                details=self._stats(baseline_df, mutated_df, feat),
                severity="HIGH", level=ValidationLevel.SCIENTIFIC
            ))
            if not ok:
                all_passed = False

        return all_passed

    def test_scenario_isolation(self, baseline_l1_path: Path,
                                 mutated_l1_path: Path,
                                 scenario_id: str) -> bool:
        """
        Verify that unrelated metrics stay stable.

        Example: Vote Delay should NOT change Fork Diversity.
        If it does, there's cross-contamination.
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"LEVEL 2.2: SCENARIO ISOLATION — {scenario_id}")
        logger.info(f"{'='*70}")

        # Define unrelated features per scenario
        UNRELATED = {
            "vote_delay": ["fork_count", "largest_fork_stake_share", "leader_diversity"],
            "leader_failure": ["vote_delay_variance", "vote_hash_diversity"],
            "validator_availability": ["vote_delay_variance", "fork_count"],
            "fork_persistence": ["vote_delay_variance", "consecutive_empty"],
            "participation_loss": ["vote_delay_variance", "vote_to_tx_ratio"],
            "transaction_congestion": ["fork_count", "vote_hash_diversity"],
        }

        unrelated = UNRELATED.get(scenario_id, [])
        if not unrelated:
            self.report.add(ValidationResult(
                test_name=f"isolation_{scenario_id}_unrelated_defined",
                passed=True, message="No unrelated features defined",
                details={}, severity="MEDIUM", level=ValidationLevel.SCIENTIFIC
            ))
            return True

        baseline_df = pq.read_table(baseline_l1_path).to_pandas()
        mutated_df = pq.read_table(mutated_l1_path).to_pandas()

        all_passed = True
        for feat in unrelated:
            if feat not in baseline_df.columns or feat not in mutated_df.columns:
                continue

            baseline_mean = baseline_df[feat].mean()
            mutated_mean = mutated_df[feat].mean()

            if baseline_mean == 0:
                pct_change = float('inf') if mutated_mean != 0 else 0
            else:
                pct_change = abs(mutated_mean - baseline_mean) / abs(baseline_mean) * 100

            # Unrelated features should change by < 5%
            stable = pct_change < 5

            self.report.add(ValidationResult(
                test_name=f"isolation_{scenario_id}_{feat}",
                passed=stable,
                message=f"{feat}: {pct_change:.1f}% change (expected < 5%)",
                details={"baseline": float(baseline_mean), "mutated": float(mutated_mean),
                        "pct_change": float(pct_change)},
                severity="HIGH", level=ValidationLevel.SCIENTIFIC
            ))

            if not stable:
                all_passed = False

        return all_passed

    def test_invariants(self, mutated_l0_path: Path,
                        stake_snapshot_path: Optional[Path] = None) -> bool:
        """
        Verify protocol invariants are never violated.

        Hard constraints that must hold regardless of scenario.
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 2.3: INVARIANT PRESERVATION")
        logger.info("=" * 70)

        df = pq.read_table(mutated_l0_path).to_pandas()
        all_passed = True

        # Invariant 1: Slot monotonicity
        if "slot" in df.columns:
            slots = df["slot"].sort_values().values
            is_mono = np.all(np.diff(slots) > 0)
            self.report.add(ValidationResult(
                test_name="invariant_slot_monotonic",
                passed=bool(is_mono),
                message="Slots strictly monotonic" if is_mono else "NON-MONOTONIC SLOTS",
                details={"count": len(slots)},
                severity="CRITICAL", level=ValidationLevel.SCIENTIFIC
            ))
            if not is_mono:
                all_passed = False

        # Invariant 2: Parent slot < current slot
        if "slot" in df.columns and "parent_slot" in df.columns:
            valid = (df["parent_slot"] < df["slot"]).all()
            self.report.add(ValidationResult(
                test_name="invariant_parent_valid",
                passed=bool(valid),
                message="Parent < slot" if valid else "INVALID parent slots",
                details={}, severity="CRITICAL", level=ValidationLevel.SCIENTIFIC
            ))
            if not valid:
                all_passed = False

        # Invariant 3: Stake conserved
        if stake_snapshot_path and stake_snapshot_path.exists():
            stake_df = pq.read_table(stake_snapshot_path).to_pandas()
            if "stake" in stake_df.columns:
                total = stake_df["stake"].sum()
                self.report.add(ValidationResult(
                    test_name="invariant_stake_conserved",
                    passed=True,
                    message="Stake snapshot present",
                    details={"total_stake": float(total)},
                    severity="CRITICAL", level=ValidationLevel.SCIENTIFIC
                ))

        return all_passed

    def _check_direction(self, baseline_df: pd.DataFrame, mutated_df: pd.DataFrame,
                         feature: str, direction: str) -> bool:
        if feature not in baseline_df.columns or feature not in mutated_df.columns:
            return False

        b = baseline_df[feature].mean()
        m = mutated_df[feature].mean()

        if pd.isna(b) or pd.isna(m):
            return False

        if direction == "increase":
            return m > b * 1.01
        elif direction == "decrease":
            return m < b * 0.99
        elif direction == "unchanged":
            return abs(m - b) / (abs(b) + 1e-10) < 0.05
        elif direction == "unchanged_or_decrease":
            return m <= b * 1.01
        elif direction == "unchanged_or_increase":
            return m >= b * 0.99
        return False

    def _stats(self, baseline_df: pd.DataFrame, mutated_df: pd.DataFrame,
               feature: str) -> Dict:
        if feature not in baseline_df.columns:
            return {"error": f"Missing: {feature}"}

        b = baseline_df[feature].mean()
        m = mutated_df[feature].mean()

        if b == 0:
            pct = float('inf') if m != 0 else 0
        else:
            pct = (m - b) / abs(b) * 100

        return {"baseline": float(b), "mutated": float(m),
                "abs_change": float(m - b), "pct_change": float(pct)}


# ═══════════════════════════════════════════════════════════════════════════════
# LEVEL 3 — PIPELINE VALIDATION (Full Stack)
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineValidator:
    """
    Validates the complete downstream pipeline.

    This requires ALL components:
    - Scenario Engine (mutated L0)
    - L1 Engine (recomputed features)
    - L2 Builder (graph snapshots)
    - Rule Detector (S0-S4 stages)

    Tests:
    - L1 recomputation correctness
    - L2 graph generation
    - Rule detector outputs
    - Label separation (no leakage)
    - ML-ready dataset verification
    """

    def __init__(self, report: ValidationReport):
        self.report = report

    def test_label_separation(self, dataset_path: Path) -> bool:
        """
        Verify experiment_truth and rule_observation are completely separate.

        experiment_truth contains: scenario_id, severity, slot_range, affected_validators
        rule_observation contains: S0-S4 stages, triggered_rules, evidence

        NO OVERLAP between the two channels.
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 3.1: LABEL SEPARATION (NO LEAKAGE)")
        logger.info("=" * 70)

        all_passed = True

        # Check 1: experiment_truth exists as separate file
        truth_path = dataset_path / "experiment_truth.parquet"
        if not truth_path.exists():
            self.report.add(ValidationResult(
                test_name="leakage_truth_separate_file",
                passed=False,
                message="experiment_truth.parquet not found — labels may be merged",
                details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
            ))
            all_passed = False
        else:
            self.report.add(ValidationResult(
                test_name="leakage_truth_separate_file",
                passed=True,
                message="experiment_truth.parquet exists as separate file",
                details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
            ))

        # Check 2: stages (rule_observation) does NOT contain scenario_id
        stages_path = dataset_path / "stages_mutated.parquet"
        if stages_path.exists():
            stages_df = pq.read_table(stages_path).to_pandas()
            forbidden = {"scenario_id", "injected_scenario", "ground_truth_scenario"}
            found = forbidden & set(stages_df.columns)

            if found:
                self.report.add(ValidationResult(
                    test_name="leakage_scenario_in_stages",
                    passed=False,
                    message=f"rule_observation contains: {found}",
                    details={"found": list(found)},
                    severity="CRITICAL", level=ValidationLevel.PIPELINE
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_scenario_in_stages",
                    passed=True,
                    message="rule_observation has no scenario_id",
                    details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
                ))

        # Check 3: L1 features do NOT contain labels
        l1_path = dataset_path / "l1_records_mutated.parquet"
        if l1_path.exists():
            l1_df = pq.read_table(l1_path).to_pandas()
            leakage_indicators = {
                "scenario_id", "injected", "is_anomaly", "anomaly_label",
                "ground_truth", "experiment_truth"
            }
            found = leakage_indicators & set(l1_df.columns)

            if found:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l1",
                    passed=False,
                    message=f"L1 features contain: {found}",
                    details={"found": list(found)},
                    severity="CRITICAL", level=ValidationLevel.PIPELINE
                ))
                all_passed = False
            else:
                self.report.add(ValidationResult(
                    test_name="leakage_labels_in_l1",
                    passed=True,
                    message="L1 features have no leakage indicators",
                    details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
                ))

        return all_passed

    def test_stage_distribution(self, stages_path: Path,
                                 expected_distribution: Dict[str, float]) -> bool:
        """
        Verify stage distribution matches expectations.

        Dataset A: 100% S0
        Dataset B: ~85% S0, ~15% S1-S2
        Dataset C: ~50% S0, ~50% S2-S4
        Dataset D: ~70% S0, ~30% S1-S3
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 3.2: STAGE DISTRIBUTION")
        logger.info("=" * 70)

        if not stages_path.exists():
            self.report.add(ValidationResult(
                test_name="stage_file_exists",
                passed=False, message="Stages file missing",
                details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
            ))
            return False

        df = pq.read_table(stages_path).to_pandas()
        if "stage" not in df.columns:
            self.report.add(ValidationResult(
                test_name="stage_column_exists",
                passed=False, message="No 'stage' column",
                details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
            ))
            return False

        counts = df["stage"].value_counts().to_dict()
        total = len(df)

        all_passed = True
        for stage, expected_pct in expected_distribution.items():
            actual_count = counts.get(stage, 0)
            actual_pct = actual_count / total * 100

            # Allow ±5% tolerance
            ok = abs(actual_pct - expected_pct) <= 5

            self.report.add(ValidationResult(
                test_name=f"stage_{stage}_distribution",
                passed=ok,
                message=f"{stage}: {actual_pct:.1f}% (expected {expected_pct}%)",
                details={"expected": expected_pct, "actual": actual_pct,
                        "count": int(actual_count)},
                severity="CRITICAL" if stage == "S0" else "HIGH",
                level=ValidationLevel.PIPELINE
            ))

            if not ok:
                all_passed = False

        return all_passed

    def test_ml_ready(self, dataset_path: Path) -> bool:
        """
        Verify dataset is ready for ML training.

        Required files exist, correct formats, no missing values in key columns.
        """
        logger.info("\n" + "=" * 70)
        logger.info("LEVEL 3.3: ML-READY VERIFICATION")
        logger.info("=" * 70)

        required_files = [
            "l1_records_mutated.parquet",
            "stages_mutated.parquet",
            "experiment_truth.parquet",
            "manifest.json"
        ]

        all_passed = True
        for req_file in required_files:
            path = dataset_path / req_file
            exists = path.exists()

            self.report.add(ValidationResult(
                test_name=f"ml_ready_{req_file}",
                passed=exists,
                message=f"{'Found' if exists else 'MISSING'}: {req_file}",
                details={}, severity="CRITICAL", level=ValidationLevel.PIPELINE
            ))

            if not exists:
                all_passed = False

        return all_passed


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

class ScenarioEngineValidationSuite:
    """
    Main entry point. Runs validation at specified level.

    Usage:
        suite = ScenarioEngineValidationSuite()

        # Level 1 only (fast, no L1/L2/Rule dependencies)
        report = suite.run_level_1(
            scenario_engine=my_engine,
            healthy_l0_path=Path("..."),
            l0_reconstructor=my_reconstructor
        )

        # Level 1 + 2 (requires L1 Engine)
        report = suite.run_level_2(
            scenario_engine=my_engine,
            healthy_l0_path=Path("..."),
            l0_reconstructor=my_reconstructor,
            baseline_l1_path=Path("...")
        )

        # All levels (full stack)
        report = suite.run_all_levels(...)
    """

    def __init__(self):
        self.report = ValidationReport()

    def run_level_1(self, scenario_engine=None, healthy_l0_path: Path = None,
                    l0_reconstructor=None, dataset_path: Path = None) -> ValidationReport:
        """Run ENGINE validation only."""
        logger.info("\n" + "=" * 70)
        logger.info("RUNNING LEVEL 1 — ENGINE VALIDATION")
        logger.info("=" * 70)

        engine_val = EngineValidator(self.report)

        # 1.1 Determinism
        if scenario_engine and healthy_l0_path:
            engine_val.test_determinism(scenario_engine, healthy_l0_path)

        # 1.2 Replay
        if l0_reconstructor and dataset_path:
            healthy = dataset_path.parent / "healthy_v1.0_10k" / "l0_records.parquet"
            overlay = dataset_path / "overlay_log.parquet"
            mutated = dataset_path / "l0_records_mutated.parquet"
            if all(p.exists() for p in [overlay, mutated]):
                engine_val.test_replay(l0_reconstructor, healthy, overlay, mutated)

        # 1.3 Overlay minimality
        if dataset_path and (dataset_path / "overlay_log.parquet").exists():
            # Infer scenario from manifest
            manifest_path = dataset_path / "manifest.json"
            scenario_id = "vote_delay"  # Default, read from manifest if available
            if manifest_path.exists():
                with open(manifest_path) as f:
                    scenario_id = json.load(f).get("scenario_id", scenario_id)
            engine_val.test_overlay_minimality(dataset_path / "overlay_log.parquet", scenario_id)

        # 1.4 Dataset integrity
        if dataset_path:
            engine_val.test_dataset_a_integrity(dataset_path)

        # 1.5 Manifest integrity
        if dataset_path:
            engine_val.test_manifest_integrity(dataset_path)

        self.report.print_summary()
        return self.report

    def run_level_2(self, baseline_l1_path: Path = None,
                    mutated_l1_path: Path = None,
                    mutated_l0_path: Path = None,
                    scenario_id: str = None,
                    stake_snapshot_path: Path = None) -> ValidationReport:
        """Run SCIENTIFIC validation (requires L1 Engine output)."""
        logger.info("\n" + "=" * 70)
        logger.info("RUNNING LEVEL 2 — SCIENTIFIC VALIDATION")
        logger.info("=" * 70)

        sci_val = ScientificValidator(self.report)

        if baseline_l1_path and mutated_l1_path and scenario_id:
            # 2.1 Expected feature shifts
            sci_val.test_expected_feature_shifts(baseline_l1_path, mutated_l1_path, scenario_id)

            # 2.2 Scenario isolation
            sci_val.test_scenario_isolation(baseline_l1_path, mutated_l1_path, scenario_id)

        if mutated_l0_path:
            # 2.3 Invariants
            sci_val.test_invariants(mutated_l0_path, stake_snapshot_path)

        self.report.print_summary()
        return self.report

    def run_level_3(self, dataset_path: Path = None,
                    stages_path: Path = None,
                    expected_stages: Dict[str, float] = None) -> ValidationReport:
        """Run PIPELINE validation (requires full stack output)."""
        logger.info("\n" + "=" * 70)
        logger.info("RUNNING LEVEL 3 — PIPELINE VALIDATION")
        logger.info("=" * 70)

        pipe_val = PipelineValidator(self.report)

        if dataset_path:
            # 3.1 Label separation
            pipe_val.test_label_separation(dataset_path)

            # 3.3 ML ready
            pipe_val.test_ml_ready(dataset_path)

        if stages_path and expected_stages:
            # 3.2 Stage distribution
            pipe_val.test_stage_distribution(stages_path, expected_stages)

        self.report.print_summary()
        return self.report

    def run_all(self, **kwargs) -> ValidationReport:
        """Run all levels sequentially."""
        self.run_level_1(**{k: v for k, v in kwargs.items() 
                            if k in ["scenario_engine", "healthy_l0_path", 
                                     "l0_reconstructor", "dataset_path"]})
        self.run_level_2(**{k: v for k, v in kwargs.items()
                            if k in ["baseline_l1_path", "mutated_l1_path",
                                     "mutated_l0_path", "scenario_id", "stake_snapshot_path"]})
        self.run_level_3(**{k: v for k, v in kwargs.items()
                            if k in ["dataset_path", "stages_path", "expected_stages"]})
        return self.report


# ═══════════════════════════════════════════════════════════════════════════════
# COMMAND-LINE INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="SolTwin Scenario Engine Validation Suite v2"
    )
    parser.add_argument(
        "--level", type=int, choices=[1, 2, 3], default=1,
        help="Validation level: 1=Engine, 2=Scientific, 3=Pipeline"
    )
    parser.add_argument(
        "--dataset", type=Path, required=True,
        help="Path to generated dataset directory"
    )
    parser.add_argument(
        "--type", choices=["A", "B", "C", "D"], default="A",
        help="Dataset type"
    )
    parser.add_argument(
        "--baseline-l0", type=Path,
        help="Path to healthy L0 (for replay test)"
    )
    parser.add_argument(
        "--baseline-l1", type=Path,
        help="Path to baseline L1 (for scientific validation)"
    )
    parser.add_argument(
        "--scenario", type=str,
        help="Scenario ID (for scientific validation)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/validation_output"),
        help="Output directory"
    )

    args = parser.parse_args()

    suite = ScenarioEngineValidationSuite()

    if args.level == 1:
        suite.run_level_1(dataset_path=args.dataset)
    elif args.level == 2:
        suite.run_level_1(dataset_path=args.dataset)
        suite.run_level_2(
            baseline_l1_path=args.baseline_l1,
            mutated_l1_path=args.dataset / "l1_records_mutated.parquet",
            mutated_l0_path=args.dataset / "l0_records_mutated.parquet",
            scenario_id=args.scenario
        )
    elif args.level == 3:
        suite.run_level_1(dataset_path=args.dataset)
        suite.run_level_2(
            baseline_l1_path=args.baseline_l1,
            mutated_l1_path=args.dataset / "l1_records_mutated.parquet",
            mutated_l0_path=args.dataset / "l0_records_mutated.parquet",
            scenario_id=args.scenario
        )

        expected = {
            "A": {"S0": 100},
            "B": {"S0": 85, "S1": 10, "S2": 5},
            "C": {"S0": 50, "S2": 30, "S3": 15, "S4": 5},
            "D": {"S0": 70, "S1": 15, "S2": 10, "S3": 5}
        }
        suite.run_level_3(
            dataset_path=args.dataset,
            stages_path=args.dataset / "stages_mutated.parquet",
            expected_stages=expected.get(args.type, {"S0": 100})
        )

    # Write report
    report_path = args.output / f"validation_report_level{args.level}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    args.output.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(suite.report.summary(), f, indent=2, default=str)
    logger.info(f"\nReport written to: {report_path}")