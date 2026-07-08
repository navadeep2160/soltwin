"""
SolTwin v8.1 — L1 QA
Sanity checks for L1 metrics against protocol expectations.
"""

import logging
from typing import Dict, List, Tuple

from src.core.models import L1Record

logger = logging.getLogger(__name__)


class L1QA:
    """Quality assurance checks for L1 consensus metrics."""

    # Protocol-grounded expected ranges (from v8.0 architecture)
    EXPECTED_RANGES = {
        "vote_count": (500, 3000),           # ~1000-2000 normal, wide tolerance
        "stake_participation": (0.67, 1.0),   # >2/3 for consensus
        "fork_count": (0, 2),                # Normally 1, occasional 2
        "empty_slot_rate": (0.0, 0.05),      # <5% normally
        "vote_to_tx_ratio": (0.1, 1.0),      # Votes should be significant fraction
        "confirmation_latency": (0, 32),     # ~32 slots for finality
        "consecutive_empty": (0, 5),          # Rarely >5 in normal conditions
    }

    def __init__(self):
        self.violations: List[str] = []
        self.warnings: List[str] = []

    def _stake_participation(self, l1: L1Record) -> float:
        """Compute stake participation from stake_weighted_votes."""
        total_stake = sum(l1.stake_weighted_votes.values())
        # Assume ~500M total stake for rough check
        # Exact check requires epoch stake snapshot
        return min(total_stake / 500_000_000_000, 1.0) if total_stake > 0 else 0.0

    def check_slot(self, l1: L1Record) -> Tuple[bool, List[str], List[str]]:
        """Run all QA checks on a single L1 record."""
        self.violations = []
        self.warnings = []

        # Vote count range
        if not (self.EXPECTED_RANGES["vote_count"][0] <= l1.vote_count <= self.EXPECTED_RANGES["vote_count"][1]):
            self.warnings.append(
                f"slot {l1.slot}: vote_count={l1.vote_count} outside range {self.EXPECTED_RANGES['vote_count']}"
            )

        # Fork count
        if l1.fork_count > self.EXPECTED_RANGES["fork_count"][1]:
            self.warnings.append(
                f"slot {l1.slot}: fork_count={l1.fork_count} > {self.EXPECTED_RANGES['fork_count'][1]}"
            )

        # Empty slot rate
        if l1.empty_slot_rate > self.EXPECTED_RANGES["empty_slot_rate"][1]:
            self.warnings.append(
                f"slot {l1.slot}: empty_slot_rate={l1.empty_slot_rate:.3f} > {self.EXPECTED_RANGES['empty_slot_rate'][1]}"
            )

        # Vote-to-tx ratio
        if not (self.EXPECTED_RANGES["vote_to_tx_ratio"][0] <= l1.vote_to_tx_ratio <= self.EXPECTED_RANGES["vote_to_tx_ratio"][1]):
            self.warnings.append(
                f"slot {l1.slot}: vote_to_tx_ratio={l1.vote_to_tx_ratio:.3f} outside range"
            )

        # Consecutive empty
        if l1.consecutive_empty > self.EXPECTED_RANGES["consecutive_empty"][1]:
            self.violations.append(
                f"slot {l1.slot}: consecutive_empty={l1.consecutive_empty} > {self.EXPECTED_RANGES['consecutive_empty'][1]} — possible cascade"
            )

        # Stake participation rough check
        stake_part = self._stake_participation(l1)
        if stake_part < self.EXPECTED_RANGES["stake_participation"][0]:
            self.violations.append(
                f"slot {l1.slot}: stake_participation ~{stake_part:.3f} < {self.EXPECTED_RANGES['stake_participation'][0]} — consensus at risk"
            )

        passed = len(self.violations) == 0
        if not passed:
            logger.error(f"L1 QA FAILED slot {l1.slot}: {len(self.violations)} violations, {len(self.warnings)} warnings")
        elif self.warnings:
            logger.warning(f"L1 QA WARN slot {l1.slot}: {len(self.warnings)} warnings")

        return passed, self.violations, self.warnings

    def check_batch(self, l1_records: List[L1Record]) -> Dict[str, int]:
        """Run QA on batch, return summary."""
        total_violations = 0
        total_warnings = 0
        failed_slots = 0

        for l1 in l1_records:
            passed, v, w = self.check_slot(l1)
            total_violations += len(v)
            total_warnings += len(w)
            if not passed:
                failed_slots += 1

        summary = {
            "total_checked": len(l1_records),
            "failed_slots": failed_slots,
            "total_violations": total_violations,
            "total_warnings": total_warnings,
        }
        logger.info(f"L1 QA batch: {summary}")
        return summary

    def get_expected_ranges(self) -> Dict[str, Tuple[float, float]]:
        """Return expected ranges for documentation."""
        return dict(self.EXPECTED_RANGES)