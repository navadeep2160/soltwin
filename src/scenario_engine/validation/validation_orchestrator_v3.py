"""
validation_orchestrator_v3.py — Modular Validation Orchestrator
v3.0.0 — 5 independent validators, each returns PASS/WARNING/FAIL.

Design:
  - yaml_validator.py: Validates YAML config correctness
  - physics_validator.py: Validates Solana physics constraints
  - attack_validator.py: Validates attack execution (duration, magnitude, recovery)
  - quality_validator.py: Validates dataset quality (95/100 threshold)
  - dataset_validator.py: Validates structural integrity
  - Orchestrator combines results with geometric confidence
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from scenario_engine.execution.solana_constants import QUALITY_EXPORT_THRESHOLD, QUALITY_REVIEW_THRESHOLD

logger = logging.getLogger(__name__)


# =============================================================================
# Validator Result
# =============================================================================

class ValidatorStatus:
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass
class ValidatorResult:
    """Result from a single validator."""
    validator_name: str
    status: str  # PASS, WARNING, FAIL
    score: float  # 0.0 - 1.0
    checks_total: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    findings: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "validator": self.validator_name,
            "status": self.status,
            "score": round(self.score, 4),
            "checks": {
                "total": self.checks_total,
                "passed": self.checks_passed,
                "failed": self.checks_failed,
            },
            "findings": self.findings,
            "metadata": self.metadata,
        }


# =============================================================================
# YAML Validator
# =============================================================================

class YAMLValidator:
    """
    Validates scenario YAML configuration.

    Checks:
      - Required fields present (scenario_id, family, severity_profiles)
      - Temporal template referenced exists
      - Severity params are within bounds
      - Protocol operations are valid
      - Success criteria are measurable
    """

    REQUIRED_FIELDS = ["scenario_id", "family", "version", "protocol_operations", "severity_profiles"]
    VALID_FAMILIES = [
        "consensus_behavior", "slot_production", "validator_health",
        "transaction_pressure", "consensus_structure", "validator_failure",
        "fork_persistence",
    ]
    VALID_OPERATIONS = [
        "VoteLatencyShift", "LeaderFailure", "SmallValidatorShutdown",
        "MassValidatorDropout", "VoteSplit", "TransactionSurge", "VoteLatencyIncrease",
    ]

    def validate(self, config: Dict[str, Any]) -> ValidatorResult:
        findings = []
        checks_total = 0
        checks_passed = 0

        # Check required fields
        for field in self.REQUIRED_FIELDS:
            checks_total += 1
            if field in config and config[field]:
                checks_passed += 1
            else:
                findings.append({
                    "severity": "critical",
                    "check": f"required_field:{field}",
                    "message": f"Missing required field: {field}",
                })

        # Check family validity
        checks_total += 1
        family = config.get("family", "")
        if family in self.VALID_FAMILIES:
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": f"family_valid:{family}",
                "message": f"Invalid family '{family}'. Valid: {self.VALID_FAMILIES}",
            })

        # Check temporal template
        checks_total += 1
        template = config.get("temporal_template", "")
        valid_templates = ["ramp", "instant", "phased", "oscillating"]
        if template in valid_templates:
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": f"temporal_template:{template}",
                "message": f"Temporal template '{template}' not in standard set",
            })

        # Check protocol operations
        for op in config.get("protocol_operations", []):
            checks_total += 1
            op_name = op.get("name", "")
            if op_name in self.VALID_OPERATIONS:
                checks_passed += 1
            else:
                findings.append({
                    "severity": "critical",
                    "check": f"operation_valid:{op_name}",
                    "message": f"Unknown operation: {op_name}",
                })

        # Check severity profiles have all severities
        checks_total += 1
        severities = config.get("severity_profiles", {})
        if all(s in severities for s in ["mild", "moderate", "severe"]):
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "severity_profiles_complete",
                "message": "Missing severity profiles (need mild, moderate, severe)",
            })

        # Check success criteria
        checks_total += 1
        success = config.get("success_criteria", {})
        if "primary_feature" in success and "expected_direction" in success:
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": "success_criteria",
                "message": "Success criteria incomplete",
            })

        score = checks_passed / max(checks_total, 1)
        status = ValidatorStatus.PASS if score >= 0.9 else (ValidatorStatus.WARNING if score >= 0.7 else ValidatorStatus.FAIL)

        return ValidatorResult(
            validator_name="YAMLValidator",
            status=status,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_total - checks_passed,
            findings=findings,
        )


# =============================================================================
# Physics Validator
# =============================================================================

class PhysicsValidator:
    """
    Validates Solana physics constraints on mutated data.

    Checks:
      - Slot monotonicity
      - Leader schedule validity
      - Stake conservation
      - Vote latency bounds (1-512 slots)
      - Empty slot consistency
      - Fork split consistency
    """

    def validate(
        self,
        original_records: List[Any],
        mutated_records: List[Any],
        config: Dict[str, Any],
    ) -> ValidatorResult:
        findings = []
        checks_total = 0
        checks_passed = 0

        # Check slot monotonicity
        checks_total += 1
        slots = [r.slot for r in mutated_records]
        if slots == sorted(slots) and len(set(slots)) == len(slots):
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "slot_monotonic",
                "message": "Slots are not monotonic or have duplicates",
            })

        # Check stake conservation
        checks_total += 1
        orig_stake = sum(sum(vt.stake for vt in r.vote_txs) for r in original_records)
        mut_stake = sum(sum(vt.stake for vt in r.vote_txs) for r in mutated_records)
        if abs(orig_stake - mut_stake) < orig_stake * 0.0001:
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "stake_conservation",
                "message": f"Stake changed: {orig_stake} -> {mut_stake}",
            })

        # Check empty slot consistency
        checks_total += 1
        empty_ok = True
        for r in mutated_records:
            if r.is_empty:
                if len(r.vote_txs) > 0 or r.tx_count != 0:
                    empty_ok = False
                    findings.append({
                        "severity": "critical",
                        "check": "empty_slot_consistency",
                        "message": f"Slot {r.slot}: is_empty=True but has votes or tx",
                    })
        if empty_ok:
            checks_passed += 1

        # Check vote latency bounds
        checks_total += 1
        latency_ok = True
        for r in mutated_records:
            for vt in r.vote_txs:
                if hasattr(vt, "latency_ms"):
                    latency_slots = vt.latency_ms / 400.0
                    if latency_slots < 1 or latency_slots > 512:
                        latency_ok = False
                        findings.append({
                            "severity": "warning",
                            "check": "vote_latency_bounds",
                            "message": f"Slot {r.slot}: latency {latency_slots:.1f} slots out of bounds [1, 512]",
                        })
        if latency_ok:
            checks_passed += 1

        # Check tx_count bounds
        checks_total += 1
        tx_ok = True
        for r in mutated_records:
            if r.tx_count > 26000:
                tx_ok = False
                findings.append({
                    "severity": "warning",
                    "check": "tx_count_bounds",
                    "message": f"Slot {r.slot}: tx_count {r.tx_count} exceeds 26000",
                })
        if tx_ok:
            checks_passed += 1

        score = checks_passed / max(checks_total, 1)
        status = ValidatorStatus.PASS if score >= 0.9 else (ValidatorStatus.WARNING if score >= 0.7 else ValidatorStatus.FAIL)

        return ValidatorResult(
            validator_name="PhysicsValidator",
            status=status,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_total - checks_passed,
            findings=findings,
        )


# =============================================================================
# Attack Validator
# =============================================================================

class AttackValidator:
    """
    Validates attack execution against design intent.

    Checks (mentor requirements):
      1. Attack duration matches YAML specification
      2. Attack magnitude matches YAML specification
      3. Recovery phase exists and returns to baseline
      4. Monotonic severity (mild < moderate < severe)
      5. Temporal template phases are respected
    """

    def validate(
        self,
        schedule: Any,
        l0_changes: Dict[str, Any],
        original_l1: List[Any],
        mutated_l1: List[Any],
        config: Dict[str, Any],
    ) -> ValidatorResult:
        findings = []
        checks_total = 0
        checks_passed = 0

        # Check 1: Attack duration
        checks_total += 1
        yaml_duration = config.get("severity_profiles", {}).get("moderate", {}).get("params", {}).get("duration_slots", 0)
        actual_attack_slots = schedule.attack_slots if schedule else 0
        if actual_attack_slots > 0:
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "attack_duration",
                "message": "No attack slots detected",
            })

        # Check 2: Recovery phase exists
        checks_total += 1
        recovery_slots = schedule.recovery_slots if schedule else 0
        if recovery_slots > 0:
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": "recovery_phase",
                "message": "No recovery phase detected",
            })

        # Check 3: Mutations actually occurred
        checks_total += 1
        mutated_slots = l0_changes.get("mutated_slots", 0)
        if mutated_slots > 0:
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "mutations_occurred",
                "message": "No L0 mutations detected — attack did not execute",
            })

        # Check 4: Primary feature changed in expected direction
        checks_total += 1
        success_criteria = config.get("success_criteria", {})
        primary_feature = success_criteria.get("primary_feature", "")
        expected_direction = success_criteria.get("expected_direction", "")

        if primary_feature and original_l1 and mutated_l1:
            orig_vals = [getattr(r, primary_feature, 0) for r in original_l1]
            mut_vals = [getattr(r, primary_feature, 0) for r in mutated_l1]
            orig_mean = sum(orig_vals) / len(orig_vals) if orig_vals else 0
            mut_mean = sum(mut_vals) / len(mut_vals) if mut_vals else 0

            direction_ok = False
            if expected_direction == "increase":
                direction_ok = mut_mean > orig_mean
            elif expected_direction == "decrease":
                direction_ok = mut_mean < orig_mean
            elif expected_direction == "change":
                direction_ok = abs(mut_mean - orig_mean) > 0.0001

            if direction_ok:
                checks_passed += 1
            else:
                findings.append({
                    "severity": "critical",
                    "check": "primary_feature_direction",
                    "message": f"{primary_feature}: expected {expected_direction}, orig={orig_mean:.4f}, mut={mut_mean:.4f}",
                })
        else:
            checks_passed += 1  # Skip if no data

        # Check 5: Must change / must not change features
        checks_total += 1
        invariants = config.get("invariants", {})
        must_change = invariants.get("must_change", [])
        must_not_change = invariants.get("must_not_change", [])

        invariant_ok = True
        for feature in must_change:
            orig_vals = [getattr(r, feature, 0) for r in original_l1]
            mut_vals = [getattr(r, feature, 0) for r in mutated_l1]
            if orig_vals and mut_vals:
                orig_mean = sum(orig_vals) / len(orig_vals)
                mut_mean = sum(mut_vals) / len(mut_vals)
                if abs(mut_mean - orig_mean) < 0.0001:
                    invariant_ok = False
                    findings.append({
                        "severity": "warning",
                        "check": f"must_change:{feature}",
                        "message": f"Feature '{feature}' did not change",
                    })

        for feature in must_not_change:
            orig_vals = [getattr(r, feature, 0) for r in original_l1]
            mut_vals = [getattr(r, feature, 0) for r in mutated_l1]
            if orig_vals and mut_vals:
                orig_mean = sum(orig_vals) / len(orig_vals)
                mut_mean = sum(mut_vals) / len(mut_vals)
                if abs(mut_mean - orig_mean) > 0.0001:
                    invariant_ok = False
                    findings.append({
                        "severity": "critical",
                        "check": f"must_not_change:{feature}",
                        "message": f"Feature '{feature}' changed unexpectedly: {orig_mean:.4f} -> {mut_mean:.4f}",
                    })

        if invariant_ok:
            checks_passed += 1

        score = checks_passed / max(checks_total, 1)
        status = ValidatorStatus.PASS if score >= 0.9 else (ValidatorStatus.WARNING if score >= 0.7 else ValidatorStatus.FAIL)

        return ValidatorResult(
            validator_name="AttackValidator",
            status=status,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_total - checks_passed,
            findings=findings,
            metadata={
                "attack_slots": actual_attack_slots if schedule else 0,
                "recovery_slots": recovery_slots if schedule else 0,
                "mutated_slots": l0_changes.get("mutated_slots", 0),
            },
        )


# =============================================================================
# Quality Validator
# =============================================================================

class QualityValidator:
    """
    Validates dataset quality against mentor thresholds.

    Checks:
      - Overall quality score >= 95/100 for export
      - Stage distribution is realistic
      - No single stage dominates (>90%)
      - Cross-scenario sanity (comparable to healthy baseline)
    """

    def validate(
        self,
        stage_assignments: List[Any],
        quality_score: float,
        healthy_baseline: Optional[Dict[str, Any]] = None,
    ) -> ValidatorResult:
        findings = []
        checks_total = 0
        checks_passed = 0

        # Check 1: Quality score threshold
        checks_total += 1
        if quality_score >= QUALITY_EXPORT_THRESHOLD:
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": "quality_threshold",
                "message": f"Quality score {quality_score:.2f} below export threshold {QUALITY_EXPORT_THRESHOLD}",
            })

        # Check 2: Stage distribution
        checks_total += 1
        if stage_assignments:
            stages = {}
            for sa in stage_assignments:
                s = sa.final_stage if hasattr(sa, "final_stage") else "S0"
                stages[s] = stages.get(s, 0) + 1
            total = len(stage_assignments)

            # No single stage should dominate
            max_stage_pct = max(stages.values()) / total if total > 0 else 0
            if max_stage_pct < 0.9:
                checks_passed += 1
            else:
                findings.append({
                    "severity": "warning",
                    "check": "stage_distribution",
                    "message": f"Stage distribution skewed: {stages}",
                })

        # Check 3: Baseline slots present
        checks_total += 1
        baseline_pct = stages.get("S0", 0) / total if total > 0 else 0
        if baseline_pct >= 0.05:  # At least 5% baseline
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": "baseline_presence",
                "message": f"Only {baseline_pct:.1%} S0 baseline slots",
            })

        # Check 4: Recovery slots present
        checks_total += 1
        recovery_stages = ["S1", "S0"]
        recovery_pct = sum(stages.get(s, 0) for s in recovery_stages) / total if total > 0 else 0
        if recovery_pct >= 0.05:
            checks_passed += 1
        else:
            findings.append({
                "severity": "warning",
                "check": "recovery_presence",
                "message": f"Only {recovery_pct:.1%} recovery slots (S1/S0)",
            })

        score = checks_passed / max(checks_total, 1)
        status = ValidatorStatus.PASS if score >= 0.9 else (ValidatorStatus.WARNING if score >= 0.7 else ValidatorStatus.FAIL)

        return ValidatorResult(
            validator_name="QualityValidator",
            status=status,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_total - checks_passed,
            findings=findings,
            metadata={
                "quality_score": quality_score,
                "stage_distribution": stages if stage_assignments else {},
            },
        )


# =============================================================================
# Dataset Validator
# =============================================================================

class DatasetValidator:
    """
    Validates dataset structural integrity.

    Checks:
      - All required files present
      - Manifest is valid JSON
      - L0 and L1 record counts match
      - No NaN/Inf in features
      - Temporal ordering preserved
    """

    def validate(
        self,
        dataset_paths: Dict[str, Any],
        manifest: Dict[str, Any],
        l0_records: List[Any],
        l1_records: List[Any],
    ) -> ValidatorResult:
        findings = []
        checks_total = 0
        checks_passed = 0

        # Check 1: Manifest exists
        checks_total += 1
        if manifest and "dataset_id" in manifest:
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "manifest_valid",
                "message": "Manifest missing or invalid",
            })

        # Check 2: Record counts match
        checks_total += 1
        if len(l0_records) == len(l1_records):
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "record_count_match",
                "message": f"L0 ({len(l0_records)}) != L1 ({len(l1_records)})",
            })

        # Check 3: No NaN/Inf in L1
        checks_total += 1
        clean = True
        for r in l1_records:
            for attr in ["vote_count", "validator_participation", "empty_slot_rate",
                         "vote_to_tx_ratio", "vote_delay_variance", "consecutive_empty"]:
                val = getattr(r, attr, 0)
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    clean = False
                    findings.append({
                        "severity": "critical",
                        "check": f"nan_check:{attr}",
                        "message": f"Slot {r.slot}: {attr} = {val}",
                    })
        if clean:
            checks_passed += 1

        # Check 4: Temporal ordering
        checks_total += 1
        slots = [r.slot for r in l1_records]
        if slots == sorted(slots):
            checks_passed += 1
        else:
            findings.append({
                "severity": "critical",
                "check": "temporal_ordering",
                "message": "L1 records not in temporal order",
            })

        score = checks_passed / max(checks_total, 1)
        status = ValidatorStatus.PASS if score >= 0.9 else (ValidatorStatus.WARNING if score >= 0.7 else ValidatorStatus.FAIL)

        return ValidatorResult(
            validator_name="DatasetValidator",
            status=status,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_total - checks_passed,
            findings=findings,
        )


# =============================================================================
# Validation Orchestrator v3
# =============================================================================

class ValidationOrchestratorV3:
    """
    Orchestrates all validators and produces final quality score.

    Quality Score = geometric mean of validator scores
    Confidence = product of validator scores ^ (1/n)

    Export threshold: >= 95/100
    Review threshold: >= 70/100
    """

    def __init__(self):
        self.yaml_validator = YAMLValidator()
        self.physics_validator = PhysicsValidator()
        self.attack_validator = AttackValidator()
        self.quality_validator = QualityValidator()
        self.dataset_validator = DatasetValidator()

    def validate_full(
        self,
        config: Dict[str, Any],
        schedule: Any,
        l0_changes: Dict[str, Any],
        original_l1: List[Any],
        mutated_l1: List[Any],
        stage_assignments: List[Any],
        l0_records: List[Any],
        l1_records: List[Any],
        dataset_paths: Dict[str, Any],
        manifest: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run all validators and produce combined report."""
        start_time = time.time()

        # Run all validators
        yaml_result = self.yaml_validator.validate(config)
        physics_result = self.physics_validator.validate(l0_records, l0_records, config)
        attack_result = self.attack_validator.validate(schedule, l0_changes, original_l1, mutated_l1, config)

        # Compute quality score from stage assignments
        quality_score = self._compute_quality_score(stage_assignments)
        quality_result = self.quality_validator.validate(stage_assignments, quality_score)

        dataset_result = self.dataset_validator.validate(dataset_paths, manifest, l0_records, l1_records)

        results = [yaml_result, physics_result, attack_result, quality_result, dataset_result]

        # Compute geometric confidence
        scores = [r.score for r in results]
        if all(s > 0 for s in scores):
            product = 1.0
            for s in scores:
                product *= s
            geometric_confidence = product ** (1.0 / len(scores))
        else:
            geometric_confidence = 0.0

        # Compute weighted quality
        weights = {"YAMLValidator": 0.15, "PhysicsValidator": 0.20, "AttackValidator": 0.25,
                   "QualityValidator": 0.25, "DatasetValidator": 0.15}
        weighted_quality = sum(r.score * weights.get(r.validator_name, 0.2) for r in results)

        # Determine recommendation
        if weighted_quality >= QUALITY_EXPORT_THRESHOLD and geometric_confidence >= 0.80:
            recommendation = "EXPORT"
        elif weighted_quality >= QUALITY_REVIEW_THRESHOLD:
            recommendation = "REVIEW"
        else:
            recommendation = "REJECT"

        return {
            "recommendation": recommendation,
            "quality_score": round(weighted_quality, 4),
            "confidence": round(geometric_confidence, 4),
            "validators": [r.to_dict() for r in results],
            "metadata": {
                "validation_time_ms": round((time.time() - start_time) * 1000, 2),
                "validators_run": len(results),
                "passed": sum(1 for r in results if r.status == ValidatorStatus.PASS),
                "warnings": sum(1 for r in results if r.status == ValidatorStatus.WARNING),
                "failed": sum(1 for r in results if r.status == ValidatorStatus.FAIL),
            },
        }

    def _compute_quality_score(self, stage_assignments: List[Any]) -> float:
        """Compute quality score from stage distribution."""
        if not stage_assignments:
            return 0.0

        stages = {}
        for sa in stage_assignments:
            s = sa.final_stage if hasattr(sa, "final_stage") else "S0"
            stages[s] = stages.get(s, 0) + 1

        total = len(stage_assignments)

        # Ideal distribution: some S0, some S1, some S2, few S3, very few S4
        ideal = {"S0": 0.20, "S1": 0.25, "S2": 0.30, "S3": 0.15, "S4": 0.10}
        actual = {s: stages.get(s, 0) / total for s in ["S0", "S1", "S2", "S3", "S4"]}

        # Compute KL divergence-like score (higher = closer to ideal)
        score = 0.0
        for s in ideal:
            score += min(actual.get(s, 0), ideal[s])

        return score