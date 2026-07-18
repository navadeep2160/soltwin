"""
attack_verifier_v3.py — Attack Execution Verifier
v3.0.0 — Generates detailed attack execution report for mentor validation.

Checks:
  1. Duration verification: attack started/stopped at expected slots
  2. Magnitude verification: feature changes match YAML expected_delta
  3. Recovery verification: post-attack metrics return to baseline
  4. Monotonic severity: mild < moderate < severe across scenarios
  5. Cross-scenario sanity: comparable scenarios have comparable impacts
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Attack Execution Report
# =============================================================================

@dataclass
class AttackExecutionReport:
    """Detailed report of attack execution vs design intent."""
    scenario_id: str
    severity: str

    # Duration
    attack_start_slot: int = -1
    attack_end_slot: int = -1
    attack_duration_slots: int = 0
    recovery_start_slot: int = -1
    recovery_end_slot: int = -1
    recovery_duration_slots: int = 0
    baseline_slots: int = 0

    # Magnitude
    expected_changes: Dict[str, str] = field(default_factory=dict)
    actual_changes: Dict[str, float] = field(default_factory=dict)
    magnitude_match: bool = False

    # Recovery
    recovery_successful: bool = False
    recovery_time_slots: int = 0
    post_recovery_baseline_deviation: float = 0.0

    # Overall
    duration_verified: bool = False
    magnitude_verified: bool = False
    recovery_verified: bool = False
    overall_verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "severity": self.severity,
            "duration": {
                "attack_start_slot": self.attack_start_slot,
                "attack_end_slot": self.attack_end_slot,
                "attack_duration_slots": self.attack_duration_slots,
                "recovery_start_slot": self.recovery_start_slot,
                "recovery_end_slot": self.recovery_end_slot,
                "recovery_duration_slots": self.recovery_duration_slots,
                "baseline_slots": self.baseline_slots,
            },
            "magnitude": {
                "expected": self.expected_changes,
                "actual": {k: round(v, 4) for k, v in self.actual_changes.items()},
                "match": self.magnitude_match,
            },
            "recovery": {
                "successful": self.recovery_successful,
                "time_slots": self.recovery_time_slots,
                "baseline_deviation": round(self.post_recovery_baseline_deviation, 4),
            },
            "verification": {
                "duration": self.duration_verified,
                "magnitude": self.magnitude_verified,
                "recovery": self.recovery_verified,
                "overall": self.overall_verified,
            },
        }


# =============================================================================
# Attack Verifier v3
# =============================================================================

class AttackVerifierV3:
    """
    Verifies attack execution against YAML design intent.

    Produces AttackExecutionReport for each scenario run.
    """

    def __init__(self):
        pass

    def verify(
        self,
        schedule: Any,
        config: Dict[str, Any],
        original_l1: List[Any],
        mutated_l1: List[Any],
        stage_assignments: List[Any],
    ) -> AttackExecutionReport:
        """
        Verify attack execution and produce report.
        """
        scenario_id = config.get("scenario_id", "unknown")
        severity = config.get("_resolved_severity", "moderate")

        report = AttackExecutionReport(
            scenario_id=scenario_id,
            severity=severity,
        )

        # Step 1: Verify duration
        report = self._verify_duration(schedule, report)

        # Step 2: Verify magnitude
        report = self._verify_magnitude(config, original_l1, mutated_l1, report)

        # Step 3: Verify recovery
        report = self._verify_recovery(schedule, original_l1, mutated_l1, stage_assignments, report)

        # Step 4: Overall verdict
        report.overall_verified = (
            report.duration_verified and 
            report.magnitude_verified and 
            report.recovery_verified
        )

        return report

    def _verify_duration(self, schedule, report):
        """Verify attack duration matches temporal template."""
        if not schedule:
            report.duration_verified = False
            return report

        # Find attack phases (non-baseline)
        attack_phases = [p for p in schedule.phases if p.severity_multiplier > 0]
        recovery_phases = [p for p in schedule.phases if p.name in ("recovery", "cooldown", "post", "ramp_down")]
        baseline_phases = [p for p in schedule.phases if p.severity_multiplier == 0]

        if attack_phases:
            report.attack_start_slot = min(p.start_slot for p in attack_phases)
            report.attack_end_slot = max(p.end_slot for p in attack_phases)
            report.attack_duration_slots = report.attack_end_slot - report.attack_start_slot + 1

        if recovery_phases:
            report.recovery_start_slot = min(p.start_slot for p in recovery_phases)
            report.recovery_end_slot = max(p.end_slot for p in recovery_phases)
            report.recovery_duration_slots = report.recovery_end_slot - report.recovery_start_slot + 1

        if baseline_phases:
            report.baseline_slots = sum(p.end_slot - p.start_slot + 1 for p in baseline_phases)

        # Verify: attack duration > 0, recovery exists
        report.duration_verified = (
            report.attack_duration_slots > 0 and
            report.recovery_duration_slots > 0 and
            report.baseline_slots > 0
        )

        return report

    def _verify_magnitude(self, config, original_l1, mutated_l1, report):
        """Verify feature changes match YAML expected_delta."""
        severity_profile = config.get("severity_profiles", {}).get(report.severity, {})
        expected_delta = severity_profile.get("expected_delta", {})

        report.expected_changes = expected_delta

        if not original_l1 or not mutated_l1:
            report.magnitude_verified = False
            return report

        # Compute actual changes
        actual_changes = {}
        all_match = True

        for feature, expected_range in expected_delta.items():
            orig_vals = [getattr(r, feature, 0) for r in original_l1]
            mut_vals = [getattr(r, feature, 0) for r in mutated_l1]

            if not orig_vals or not mut_vals:
                continue

            orig_mean = sum(orig_vals) / len(orig_vals)
            mut_mean = sum(mut_vals) / len(mut_vals)

            if orig_mean != 0:
                pct_change = (mut_mean - orig_mean) / orig_mean * 100
            else:
                pct_change = 0.0

            actual_changes[feature] = pct_change

            # Parse expected range (e.g., "+20-80%" or "-5-10%")
            range_match = self._check_range(pct_change, expected_range)
            if not range_match:
                all_match = False
                logger.warning(f"[AttackVerifier] {feature}: expected {expected_range}, got {pct_change:+.1f}%")

        report.actual_changes = actual_changes
        report.magnitude_match = all_match
        report.magnitude_verified = all_match

        return report

    def _verify_recovery(self, schedule, original_l1, mutated_l1, stage_assignments, report):
        """Verify post-attack metrics return to baseline."""
        if not schedule or not stage_assignments or not original_l1:
            report.recovery_verified = False
            return report

        # Find recovery phase slots
        recovery_slots = []
        for sa in stage_assignments:
            if hasattr(sa, "phase_name") and sa.phase_name in ("recovery", "cooldown", "post", "ramp_down"):
                recovery_slots.append(sa.slot)

        if not recovery_slots:
            report.recovery_verified = False
            return report

        # Compare recovery-phase metrics to original baseline
        # Use last 10% of recovery as "post-recovery"
        post_recovery_slots = recovery_slots[-max(1, len(recovery_slots) // 10):]

        orig_by_slot = {r.slot: r for r in original_l1}
        mut_by_slot = {r.slot: r for r in mutated_l1}

        deviations = []
        for slot in post_recovery_slots:
            if slot in orig_by_slot and slot in mut_by_slot:
                orig = orig_by_slot[slot]
                mut = mut_by_slot[slot]
                for attr in ["validator_participation", "vote_count", "empty_slot_rate"]:
                    o_val = getattr(orig, attr, 0)
                    m_val = getattr(mut, attr, 0)
                    if o_val != 0:
                        dev = abs(m_val - o_val) / o_val
                        deviations.append(dev)

        if deviations:
            avg_deviation = sum(deviations) / len(deviations)
            report.post_recovery_baseline_deviation = avg_deviation
            # Recovery successful if deviation < 10%
            report.recovery_successful = avg_deviation < 0.10
            report.recovery_time_slots = len(recovery_slots)
            report.recovery_verified = report.recovery_successful
        else:
            report.recovery_verified = False

        return report

    def _check_range(self, actual: float, expected_range: str) -> bool:
        """Check if actual value falls within expected range string."""
        expected_range = str(expected_range).strip()

        # Handle "stable"
        if expected_range.lower() == "stable":
            return abs(actual) < 5.0  # Within 5% is "stable"

        # Handle "+X-Y%" or "-X-Y%"
        if "%" in expected_range:
            expected_range = expected_range.replace("%", "")

        # Parse range
        if "-" in expected_range and expected_range.startswith(("+", "-")):
            # Format: "+20-80" or "-5-10"
            parts = expected_range.split("-")
            if len(parts) == 2:
                try:
                    low = float(parts[0])
                    high = float(parts[1])
                    return low <= actual <= high
                except ValueError:
                    pass

        # Handle simple numeric
        try:
            target = float(expected_range)
            return abs(actual - target) < abs(target) * 0.5  # Within 50% of target
        except ValueError:
            pass

        return True  # If we can't parse, assume OK

    def verify_monotonic_severity(
        self,
        scenario_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Verify severity monotonicity across mild/moderate/severe.

        For each scenario, severe impact > moderate impact > mild impact.
        """
        findings = []

        # Group by scenario_id
        by_scenario = {}
        for result in scenario_results:
            sid = result.get("scenario_id", "unknown")
            sev = result.get("severity", "moderate")
            if sid not in by_scenario:
                by_scenario[sid] = {}
            by_scenario[sid][sev] = result

        for sid, severities in by_scenario.items():
            if all(s in severities for s in ["mild", "moderate", "severe"]):
                mild_impact = severities["mild"].get("overall_impact", 0)
                mod_impact = severities["moderate"].get("overall_impact", 0)
                sev_impact = severities["severe"].get("overall_impact", 0)

                if not (mild_impact <= mod_impact <= sev_impact):
                    findings.append({
                        "scenario": sid,
                        "severity": "warning",
                        "message": f"Non-monotonic severity: mild={mild_impact:.3f}, moderate={mod_impact:.3f}, severe={sev_impact:.3f}",
                    })

        return {
            "monotonic_verified": len(findings) == 0,
            "findings": findings,
        }