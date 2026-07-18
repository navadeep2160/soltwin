"""
impact_engine_v3.py — Protocol Impact Engine
v3.0.0 — Computes expected protocol impact from attack intent + observed metrics.

Design:
  - Input: AttackIntent (what the scheduler planned)
  - Input: L0/L1 features (what actually happened)
  - Output: ImpactReport with expected vs observed metrics
  - StageEngine uses this to compute final stage

Responsibilities:
  1. Compute expected participation, vote delay, empty slots, fork probability
  2. Compare expected vs observed
  3. Flag deviations (attack had more/less impact than planned)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .solana_constants import (
    SUPERMAJORITY_PCT, VOTE_THRESHOLD_DEPTH, TVC_MIN_LATENCY_SLOTS,
    PARTICIPATION_CRITICAL, PARTICIPATION_WARNING,
    EMPTY_SLOT_CRITICAL_PCT, EMPTY_SLOT_WARNING_PCT,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Impact Report
# =============================================================================

@dataclass
class ImpactReport:
    """Expected vs observed protocol impact."""
    scenario_id: str
    severity: str
    phase_name: str

    # Expected impacts (from attack design)
    expected_participation: float = 1.0
    expected_vote_delay_slots: float = 1.0
    expected_empty_slot_rate: float = 0.0
    expected_fork_depth: float = 0.0
    expected_tx_count_change: float = 0.0

    # Observed impacts (from L1 features)
    observed_participation: float = 1.0
    observed_vote_delay_slots: float = 1.0
    observed_empty_slot_rate: float = 0.0
    observed_consecutive_empty: int = 0
    observed_fork_depth: float = 0.0
    observed_tx_count: int = 0

    # Impact scores (0.0 = no impact, 1.0 = maximum impact)
    participation_impact: float = 0.0
    vote_delay_impact: float = 0.0
    empty_slot_impact: float = 0.0
    fork_impact: float = 0.0
    congestion_impact: float = 0.0

    # Overall impact (max of all dimensions)
    overall_impact: float = 0.0

    # Deviations (expected - observed)
    participation_deviation: float = 0.0
    vote_delay_deviation: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "severity": self.severity,
            "phase_name": self.phase_name,
            "expected": {
                "participation": round(self.expected_participation, 4),
                "vote_delay_slots": round(self.expected_vote_delay_slots, 2),
                "empty_slot_rate": round(self.expected_empty_slot_rate, 4),
                "fork_depth": round(self.expected_fork_depth, 2),
            },
            "observed": {
                "participation": round(self.observed_participation, 4),
                "vote_delay_slots": round(self.observed_vote_delay_slots, 2),
                "empty_slot_rate": round(self.observed_empty_slot_rate, 4),
                "consecutive_empty": self.observed_consecutive_empty,
                "fork_depth": round(self.observed_fork_depth, 2),
            },
            "impact_scores": {
                "participation": round(self.participation_impact, 4),
                "vote_delay": round(self.vote_delay_impact, 4),
                "empty_slot": round(self.empty_slot_impact, 4),
                "fork": round(self.fork_impact, 4),
                "congestion": round(self.congestion_impact, 4),
                "overall": round(self.overall_impact, 4),
            },
            "deviations": {
                "participation": round(self.participation_deviation, 4),
                "vote_delay": round(self.vote_delay_deviation, 4),
            },
        }


# =============================================================================
# Impact Engine
# =============================================================================

class ImpactEngineV3:
    """
    Computes expected and observed protocol impact.

    Uses Solana constants to translate attack parameters into expected
    protocol degradation, then compares with observed L1 features.
    """

    def __init__(self):
        pass

    def compute_expected_impact(
        self,
        scenario_id: str,
        severity: str,
        phase_name: str,
        params: Dict[str, Any],
        severity_multiplier: float,
    ) -> Dict[str, float]:
        """
        Compute expected protocol impact from attack parameters.

        Returns dict of expected metrics.
        """
        expected = {
            "participation": 1.0,
            "vote_delay_slots": float(TVC_MIN_LATENCY_SLOTS),
            "empty_slot_rate": 0.0,
            "fork_depth": 0.0,
            "tx_count_change": 0.0,
        }

        if scenario_id == "vote_delay":
            delay_slots = params.get("delay_slots", [1, 2])
            if isinstance(delay_slots, list):
                delay_slots = delay_slots[0] if len(delay_slots) > 0 else 1
            coverage_pct = params.get("coverage_pct", 10)
            # Expected: coverage_pct of validators have increased delay
            # Impact on participation: minimal (validators still vote, just late)
            expected["participation"] = 1.0 - (coverage_pct / 100.0 * 0.01)
            expected["vote_delay_slots"] = float(delay_slots)

        elif scenario_id == "leader_failure":
            coverage_pct = params.get("coverage_pct", 5)
            consecutive_slots = params.get("consecutive_slots", 1)
            if isinstance(consecutive_slots, list):
                consecutive_slots = consecutive_slots[0] if len(consecutive_slots) > 0 else 1
            # Expected: coverage_pct of slots are empty
            expected["empty_slot_rate"] = coverage_pct / 100.0
            # Consecutive empty slots reduce participation temporarily
            expected["participation"] = 1.0 - (coverage_pct / 100.0 * 0.3)

        elif scenario_id == "validator_availability":
            coverage_pct = params.get("coverage_pct", 20)
            stake_percentile = params.get("stake_percentile", 10)
            # Expected: coverage_pct of low-stake validators drop out
            # Impact on participation proportional to their stake share
            expected["participation"] = 1.0 - (coverage_pct / 100.0 * stake_percentile / 100.0 * 2)

        elif scenario_id == "transaction_congestion":
            tx_multiplier = params.get("tx_multiplier", 2.0)
            vote_drop_pct = params.get("vote_drop_pct", 5)
            # Expected: tx_count increases, vote_count may drop
            expected["tx_count_change"] = tx_multiplier - 1.0
            expected["participation"] = 1.0 - (vote_drop_pct / 100.0)

        elif scenario_id == "fork_persistence":
            split_ratio = params.get("split_ratio", 0.5)
            if isinstance(split_ratio, list):
                split_ratio = split_ratio[0] if len(split_ratio) > 0 else 0.5
            # Expected: largest fork has (1 - split_ratio) stake
            expected["fork_depth"] = 2.0  # Minimum meaningful fork

        elif scenario_id == "mass_dropout":
            dropout_pct = params.get("dropout_pct", 30)
            # Expected: participation drops by dropout_pct
            expected["participation"] = 1.0 - (dropout_pct / 100.0)

        elif scenario_id == "consensus_stall":
            coverage_pct = params.get("coverage_pct", 10)
            consecutive_slots = params.get("consecutive_slots", 3)
            if isinstance(consecutive_slots, list):
                consecutive_slots = consecutive_slots[0] if len(consecutive_slots) > 0 else 3
            # Expected: high empty slot rate, participation drops
            expected["empty_slot_rate"] = coverage_pct / 100.0
            if consecutive_slots >= VOTE_THRESHOLD_DEPTH:
                expected["participation"] = 0.5  # Severe impact
            else:
                expected["participation"] = 1.0 - (coverage_pct / 100.0 * 0.2)

        elif scenario_id == "network_partition":
            split_ratio = params.get("split_ratio", 0.5)
            if isinstance(split_ratio, list):
                split_ratio = split_ratio[0] if len(split_ratio) > 0 else 0.5
            # Expected: fork with depth proportional to partition duration
            expected["fork_depth"] = 3.0
            expected["participation"] = 1.0 - (split_ratio * 0.1)

        return expected

    def compute_observed_impact(
        self,
        l1_record: Any,  # L1Record
    ) -> Dict[str, float]:
        """
        Extract observed protocol impact from L1 record.
        """
        observed = {
            "participation": getattr(l1_record, "validator_participation", 1.0),
            "vote_delay_slots": getattr(l1_record, "vote_delay_variance", 1.0),
            "empty_slot_rate": getattr(l1_record, "empty_slot_rate", 0.0),
            "consecutive_empty": getattr(l1_record, "consecutive_empty", 0),
            "fork_depth": getattr(l1_record, "fork_depth", 0.0),
            "tx_count": getattr(l1_record, "tx_count", 0),
        }
        return observed

    def compute_impact_report(
        self,
        scenario_id: str,
        severity: str,
        phase_name: str,
        params: Dict[str, Any],
        severity_multiplier: float,
        l1_record: Any,
    ) -> ImpactReport:
        """
        Full impact report: expected vs observed.
        """
        expected = self.compute_expected_impact(scenario_id, severity, phase_name, params, severity_multiplier)
        observed = self.compute_observed_impact(l1_record)

        # Compute impact scores (0-1)
        participation_impact = max(0.0, 1.0 - observed["participation"])
        vote_delay_impact = max(0.0, (observed["vote_delay_slots"] - TVC_MIN_LATENCY_SLOTS) / 10.0)
        empty_slot_impact = min(1.0, observed["empty_slot_rate"] / EMPTY_SLOT_CRITICAL_PCT)
        fork_impact = min(1.0, observed["fork_depth"] / VOTE_THRESHOLD_DEPTH)
        congestion_impact = min(1.0, observed["tx_count"] / 26000.0)

        overall = max(participation_impact, vote_delay_impact, empty_slot_impact, fork_impact, congestion_impact)

        return ImpactReport(
            scenario_id=scenario_id,
            severity=severity,
            phase_name=phase_name,
            expected_participation=expected["participation"],
            expected_vote_delay_slots=expected["vote_delay_slots"],
            expected_empty_slot_rate=expected["empty_slot_rate"],
            expected_fork_depth=expected["fork_depth"],
            expected_tx_count_change=expected.get("tx_count_change", 0.0),
            observed_participation=observed["participation"],
            observed_vote_delay_slots=observed["vote_delay_slots"],
            observed_empty_slot_rate=observed["empty_slot_rate"],
            observed_consecutive_empty=int(observed["consecutive_empty"]),
            observed_fork_depth=observed["fork_depth"],
            observed_tx_count=int(observed["tx_count"]),
            participation_impact=participation_impact,
            vote_delay_impact=vote_delay_impact,
            empty_slot_impact=empty_slot_impact,
            fork_impact=fork_impact,
            congestion_impact=congestion_impact,
            overall_impact=overall,
            participation_deviation=expected["participation"] - observed["participation"],
            vote_delay_deviation=expected["vote_delay_slots"] - observed["vote_delay_slots"],
        )