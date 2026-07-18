"""
stage_engine_v3.py — Hybrid+ Stage Assignment Engine
v3.0.0 — Stage = max(AttackPhaseStage, ProtocolImpactStage)

Design:
  - Attack phase provides BASE stage mapping (warmup=S0, injection=S1, etc.)
  - Protocol metrics provide IMPACT stage (participation, consecutive_empty, etc.)
  - Final stage = max(base_stage, impact_stage) by severity
  - This is more realistic than phase-only or detection-only

Example:
  Peak phase → base = S3
  But participation still 98% → impact = S1
  Final = max(S3, S1) = S3

  Growth phase → base = S2
  But validators collapsed below 66% → impact = S4
  Final = max(S2, S4) = S4
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .solana_constants import (
    STAGE_S0_PARTICIPATION_MIN, STAGE_S1_PARTICIPATION_MIN,
    STAGE_S2_PARTICIPATION_MIN, STAGE_S3_PARTICIPATION_MIN,
    STAGE_S4_PARTICIPATION_MAX, STAGE_S4_CONSECUTIVE_EMPTY,
    STAGE_S3_CONSECUTIVE_EMPTY, STAGE_S2_CONSECUTIVE_EMPTY,
    STAGE_S4_VOTE_DELAY_SLOTS, STAGE_S3_VOTE_DELAY_SLOTS,
    STAGE_S2_VOTE_DELAY_SLOTS, STAGE_S4_FORK_DEPTH,
    STAGE_S3_FORK_DEPTH, STAGE_S2_FORK_DEPTH,
    VOTE_THRESHOLD_DEPTH,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Stage Mapping
# =============================================================================

STAGE_ORDER = ["S0", "S1", "S2", "S3", "S4"]
STAGE_SEVERITY = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4}


def stage_max(a: str, b: str) -> str:
    """Return the more severe stage."""
    return a if STAGE_SEVERITY[a] >= STAGE_SEVERITY[b] else b


# =============================================================================
# Stage Assignment Result
# =============================================================================

@dataclass
class StageAssignment:
    """Result of stage assignment for a single slot."""
    slot: int
    base_stage: str           # From attack phase
    impact_stage: str         # From protocol metrics
    final_stage: str          # max(base, impact)

    # Rationale
    base_reason: str = ""
    impact_reason: str = ""

    # Metrics that drove the decision
    participation: float = 1.0
    consecutive_empty: int = 0
    vote_delay_slots: float = 1.0
    fork_depth: float = 0.0
    overall_impact: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "base_stage": self.base_stage,
            "impact_stage": self.impact_stage,
            "final_stage": self.final_stage,
            "base_reason": self.base_reason,
            "impact_reason": self.impact_reason,
            "metrics": {
                "participation": round(self.participation, 4),
                "consecutive_empty": self.consecutive_empty,
                "vote_delay_slots": round(self.vote_delay_slots, 2),
                "fork_depth": round(self.fork_depth, 2),
                "overall_impact": round(self.overall_impact, 4),
            },
        }


# =============================================================================
# Stage Engine v3
# =============================================================================

class StageEngineV3:
    """
    Hybrid+ stage assignment engine.

    Algorithm per slot:
      1. Get base stage from attack phase (warmup=S0, injection=S1, etc.)
      2. Compute impact stage from observed protocol metrics
      3. final_stage = max(base_stage, impact_stage) by severity
    """

    def __init__(self):
        pass

    def assign_stage(
        self,
        slot: int,
        phase_name: str,
        phase_expected_stage: str,
        l1_record: Any,
        impact_report: Any,
    ) -> StageAssignment:
        """
        Assign stage for a single slot.

        Args:
            slot: Slot number
            phase_name: Current attack phase (warmup, injection, etc.)
            phase_expected_stage: Stage expected by this phase
            l1_record: L1 features for this slot
            impact_report: ImpactEngine report for this slot

        Returns:
            StageAssignment with base, impact, and final stages
        """
        # Step 1: Base stage from attack phase
        base_stage = self._phase_to_base_stage(phase_name, phase_expected_stage)
        base_reason = f"phase={phase_name}"

        # Step 2: Impact stage from protocol metrics
        impact_stage, impact_reason = self._compute_impact_stage(l1_record, impact_report)

        # Step 3: Final stage = max(base, impact)
        final_stage = stage_max(base_stage, impact_stage)

        return StageAssignment(
            slot=slot,
            base_stage=base_stage,
            impact_stage=impact_stage,
            final_stage=final_stage,
            base_reason=base_reason,
            impact_reason=impact_reason,
            participation=getattr(l1_record, "validator_participation", 1.0),
            consecutive_empty=getattr(l1_record, "consecutive_empty", 0),
            vote_delay_slots=getattr(l1_record, "vote_delay_variance", 1.0),
            fork_depth=getattr(l1_record, "fork_depth", 0.0),
            overall_impact=getattr(impact_report, "overall_impact", 0.0) if impact_report else 0.0,
        )

    def _phase_to_base_stage(self, phase_name: str, expected_stage: str) -> str:
        """Map attack phase to base stage."""
        # Direct mapping from phase names
        phase_map = {
            "baseline": "S0",
            "warmup": "S0",
            "pre": "S0",
            "post": "S0",
            "cooldown": "S0",
            "injection": "S1",
            "ramp_up": "S1",
            "growth": "S2",
            "peak": "S3",
            "impact": "S3",
            "recovery": "S2",
            "ramp_down": "S1",
            "trough_1": "S1",
            "trough_2": "S1",
            "spike_1": "S2",
            "spike_2": "S3",
            "spike_3": "S2",
        }

        base = phase_map.get(phase_name, expected_stage)

        # Ensure valid stage
        if base not in STAGE_ORDER:
            # Handle compound stages like "S1-S2"
            if "-" in base:
                parts = base.split("-")
                return parts[-1]  # Use more severe
            return "S0"

        return base

    def _compute_impact_stage(
        self,
        l1_record: Any,
        impact_report: Any,
    ) -> tuple:
        """
        Compute impact stage from protocol metrics.

        Returns: (stage, reason)
        """
        stages = []
        reasons = []

        # Check participation
        participation = getattr(l1_record, "validator_participation", 1.0)
        if participation < STAGE_S4_PARTICIPATION_MAX:
            stages.append("S4")
            reasons.append(f"participation={participation:.2f} < {STAGE_S4_PARTICIPATION_MAX}")
        elif participation < STAGE_S3_PARTICIPATION_MIN:
            stages.append("S3")
            reasons.append(f"participation={participation:.2f} < {STAGE_S3_PARTICIPATION_MIN}")
        elif participation < STAGE_S2_PARTICIPATION_MIN:
            stages.append("S2")
            reasons.append(f"participation={participation:.2f} < {STAGE_S2_PARTICIPATION_MIN}")
        elif participation < STAGE_S1_PARTICIPATION_MIN:
            stages.append("S1")
            reasons.append(f"participation={participation:.2f} < {STAGE_S1_PARTICIPATION_MIN}")

        # Check consecutive empty slots
        consecutive_empty = getattr(l1_record, "consecutive_empty", 0)
        if consecutive_empty >= STAGE_S4_CONSECUTIVE_EMPTY:
            stages.append("S4")
            reasons.append(f"consecutive_empty={consecutive_empty} >= {STAGE_S4_CONSECUTIVE_EMPTY}")
        elif consecutive_empty >= STAGE_S3_CONSECUTIVE_EMPTY:
            stages.append("S3")
            reasons.append(f"consecutive_empty={consecutive_empty} >= {STAGE_S3_CONSECUTIVE_EMPTY}")
        elif consecutive_empty >= STAGE_S2_CONSECUTIVE_EMPTY:
            stages.append("S2")
            reasons.append(f"consecutive_empty={consecutive_empty} >= {STAGE_S2_CONSECUTIVE_EMPTY}")

        # Check vote delay
        vote_delay = getattr(l1_record, "vote_delay_variance", 1.0)
        if vote_delay >= STAGE_S4_VOTE_DELAY_SLOTS:
            stages.append("S4")
            reasons.append(f"vote_delay={vote_delay:.1f} >= {STAGE_S4_VOTE_DELAY_SLOTS}")
        elif vote_delay >= STAGE_S3_VOTE_DELAY_SLOTS:
            stages.append("S3")
            reasons.append(f"vote_delay={vote_delay:.1f} >= {STAGE_S3_VOTE_DELAY_SLOTS}")
        elif vote_delay >= STAGE_S2_VOTE_DELAY_SLOTS:
            stages.append("S2")
            reasons.append(f"vote_delay={vote_delay:.1f} >= {STAGE_S2_VOTE_DELAY_SLOTS}")

        # Check fork depth
        fork_depth = getattr(l1_record, "fork_depth", 0.0)
        if fork_depth >= STAGE_S4_FORK_DEPTH:
            stages.append("S4")
            reasons.append(f"fork_depth={fork_depth:.1f} >= {STAGE_S4_FORK_DEPTH}")
        elif fork_depth >= STAGE_S3_FORK_DEPTH:
            stages.append("S3")
            reasons.append(f"fork_depth={fork_depth:.1f} >= {STAGE_S3_FORK_DEPTH}")
        elif fork_depth >= STAGE_S2_FORK_DEPTH:
            stages.append("S2")
            reasons.append(f"fork_depth={fork_depth:.1f} >= {STAGE_S2_FORK_DEPTH}")

        # Overall impact score
        if impact_report and hasattr(impact_report, "overall_impact"):
            overall = impact_report.overall_impact
            if overall >= 0.8:
                stages.append("S4")
                reasons.append(f"overall_impact={overall:.2f} >= 0.8")
            elif overall >= 0.6:
                stages.append("S3")
                reasons.append(f"overall_impact={overall:.2f} >= 0.6")
            elif overall >= 0.4:
                stages.append("S2")
                reasons.append(f"overall_impact={overall:.2f} >= 0.4")
            elif overall >= 0.2:
                stages.append("S1")
                reasons.append(f"overall_impact={overall:.2f} >= 0.2")

        if not stages:
            return "S0", "no impact detected"

        # Return most severe stage
        max_stage = max(stages, key=lambda s: STAGE_SEVERITY[s])
        max_idx = stages.index(max_stage)
        return max_stage, reasons[max_idx]

    def assign_stages_batch(
        self,
        schedule: Any,  # TemporalSchedule
        l1_records: List[Any],
        impact_reports: List[Any],
    ) -> List[StageAssignment]:
        """
        Assign stages for all slots in a batch.
        """
        assignments = []

        for i, l1 in enumerate(l1_records):
            slot = l1.slot

            # Find phase for this slot
            phase = schedule.get_phase_for_slot(slot) if schedule else None
            phase_name = phase.name if phase else "unknown"
            phase_stage = phase.expected_stage if phase else "S0"

            # Find impact report
            impact = impact_reports[i] if i < len(impact_reports) else None

            assignment = self.assign_stage(
                slot=slot,
                phase_name=phase_name,
                phase_expected_stage=phase_stage,
                l1_record=l1,
                impact_report=impact,
            )
            assignments.append(assignment)

        return assignments