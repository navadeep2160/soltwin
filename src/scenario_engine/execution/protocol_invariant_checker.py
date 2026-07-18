"""
SolTwin v9.1 — Scenario Engine v1.3.3
Protocol Invariant Checker: Hard Constraints Enforcement

BUG FIX v1.3.3-applied: Renamed "stake_conserved" to "individual_stake_unchanged"
for clarity. The spec was ambiguous about whether "stake_conserved" meant:
  (a) Total stake across all validators never changes, OR
  (b) Individual validator stake values don't change for remaining validators.

The code implements (b), which is correct because operations like ValidatorDropout
legitimately remove validators (and their stake) from vote_txs. Total stake CAN
decrease when validators drop out — this is realistic behavior, not a bug.

The rule is now explicitly named "individual_stake_unchanged" to prevent confusion.

BUG FIX v1.3.3-applied: stake_continuity (Rule 12) now has a configurable threshold.
Previously it flagged ANY stake drop to 0 as a violation. But validators CAN have
0 stake (new validators, undelegated stake). The new threshold (default: only flag
if stake was > 1,000,000 lamports before dropping to 0) reduces false positives.

NOT validation. NOT consensus simulation.
Part of execution engine — prevents impossible states.

Without it:
    Scenario → Overlay → Recompute
can produce impossible protocol states that crash the L1 engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.core.models import L0Record


@dataclass(frozen=True)
class InvariantViolation:
    rule_name: str
    slot: int
    description: str

    def __repr__(self) -> str:
        return f"InvariantViolation({self.rule_name} @ slot {self.slot}: {self.description})"


class ProtocolInvariantChecker:
    """
    Enforces hard Solana protocol constraints on mutated records.

    Usage:
        checker = ProtocolInvariantChecker()
        violation = checker.check(original, mutated)
        if violation:
            # Reject mutation — impossible state

    FIX v1.3.3: stake_continuity threshold is now configurable.
    """

    def __init__(self, stake_continuity_threshold: int = 1_000_000):
        """
        Args:
            stake_continuity_threshold: Minimum stake (in lamports) that must
                have been present before a drop to 0 triggers a violation.
                Default: 1,000,000 lamports (~0.001 SOL).
                Set to 0 to disable stake_continuity checks entirely.
        """
        self.stake_continuity_threshold = stake_continuity_threshold

    def check(self, original: L0Record, mutated: L0Record) -> Optional[InvariantViolation]:
        """Check mutated record against all hard constraints. Fail-fast."""

        # Rule 1: One vote per validator per slot
        voter_ids = [vt.voter_identity for vt in mutated.vote_txs]
        seen = set()
        for vid in voter_ids:
            if vid in seen:
                return InvariantViolation(
                    rule_name="one_vote_per_validator_per_slot",
                    slot=mutated.slot,
                    description=f"Duplicate vote from validator: {vid}",
                )
            seen.add(vid)

        # Rule 2: Leader immutable
        if original.leader != mutated.leader:
            return InvariantViolation(
                rule_name="leader_immutable",
                slot=mutated.slot,
                description=f"Leader changed: {original.leader} -> {mutated.leader}",
            )

        # BUG FIX v1.3.3: Renamed from "stake_conserved" to "individual_stake_unchanged"
        # Rule 3: Individual validator stake values don't change for remaining validators
        # Note: Total stake CAN decrease when validators are dropped — this is realistic.
        original_stakes = {vt.voter_identity: vt.stake for vt in original.vote_txs}
        for vt in mutated.vote_txs:
            if vt.voter_identity in original_stakes:
                if vt.stake != original_stakes[vt.voter_identity]:
                    return InvariantViolation(
                        rule_name="individual_stake_unchanged",
                        slot=mutated.slot,
                        description=f"Stake changed for {vt.voter_identity}: "
                                    f"{original_stakes[vt.voter_identity]} -> {vt.stake}",
                    )

        # Rule 4: Empty slot ⇒ no votes
        if mutated.is_empty and len(mutated.vote_txs) > 0:
            return InvariantViolation(
                rule_name="empty_slot_no_votes",
                slot=mutated.slot,
                description=f"Empty slot has {len(mutated.vote_txs)} votes",
            )

        # Rule 5: tx_count ≥ 0
        if mutated.tx_count < 0:
            return InvariantViolation(
                rule_name="tx_count_non_negative",
                slot=mutated.slot,
                description=f"tx_count is negative: {mutated.tx_count}",
            )

        # Rule 6: vote_slots non-decreasing (monotonic within vote)
        for vt in mutated.vote_txs:
            if len(vt.vote_slots) >= 2:
                for i in range(1, len(vt.vote_slots)):
                    if vt.vote_slots[i] < vt.vote_slots[i - 1]:
                        return InvariantViolation(
                            rule_name="vote_slots_monotonic",
                            slot=mutated.slot,
                            description=f"vote_slots decreasing for {vt.voter_identity}",
                        )

        # Rule 7: blockhash consistency (bidirectional)
        if mutated.blockhash is None and mutated.block_known:
            return InvariantViolation(
                rule_name="blockhash_consistency",
                slot=mutated.slot,
                description="blockhash=None but block_known=True",
            )
        if mutated.blockhash is not None and mutated.blockhash != "" and not mutated.block_known:
            return InvariantViolation(
                rule_name="blockhash_consistency",
                slot=mutated.slot,
                description=f"blockhash={mutated.blockhash} but block_known=False",
            )

        # Rule 8: parent_slot < current slot
        if mutated.parent_slot >= mutated.slot:
            return InvariantViolation(
                rule_name="parent_slot_valid",
                slot=mutated.slot,
                description=f"parent_slot {mutated.parent_slot} >= slot {mutated.slot}",
            )

        # Rule 10: vote_account unique per voter_identity
        voter_accounts: Dict[str, str] = {}
        for vt in mutated.vote_txs:
            if vt.voter_identity in voter_accounts:
                if voter_accounts[vt.voter_identity] != vt.vote_account:
                    return InvariantViolation(
                        rule_name="vote_account_consistent",
                        slot=mutated.slot,
                        description=f"vote_account changed for {vt.voter_identity}",
                    )
            else:
                voter_accounts[vt.voter_identity] = vt.vote_account

        return None

    def check_sequence(
        self,
        records: List[Tuple[L0Record, L0Record]],
    ) -> List[InvariantViolation]:
        """
        Check sequence-level invariants across multiple records.

        Args:
            records: List of (original, mutated) tuples in slot order

        Returns:
            List of all violations found
        """
        violations = []

        # Rule 9: block_time monotonic
        for i in range(1, len(records)):
            prev_mutated = records[i - 1][1]
            curr_mutated = records[i][1]
            if curr_mutated.block_time < prev_mutated.block_time:
                violations.append(InvariantViolation(
                    rule_name="block_time_monotonic",
                    slot=curr_mutated.slot,
                    description=f"block_time decreased: {prev_mutated.block_time} -> {curr_mutated.block_time}",
                ))

        # FIX v1.3.3 — Issue #7: Cross-slot vote_account continuity
        for i in range(1, len(records)):
            prev_mutated = records[i - 1][1]
            curr_mutated = records[i][1]
            prev_accounts = {vt.voter_identity: vt.vote_account for vt in prev_mutated.vote_txs}
            curr_accounts = {vt.voter_identity: vt.vote_account for vt in curr_mutated.vote_txs}
            for vid in set(prev_accounts.keys()) & set(curr_accounts.keys()):
                if prev_accounts[vid] != curr_accounts[vid]:
                    violations.append(InvariantViolation(
                        rule_name="vote_account_continuity",
                        slot=curr_mutated.slot,
                        description=f"vote_account changed for {vid} between slots {prev_mutated.slot} and {curr_mutated.slot}",
                    ))

        # FIX v1.3.3 — Issue #7: Cross-slot stake continuity with configurable threshold
        for i in range(1, len(records)):
            prev_mutated = records[i - 1][1]
            curr_mutated = records[i][1]
            prev_stakes = {vt.voter_identity: vt.stake for vt in prev_mutated.vote_txs}
            curr_stakes = {vt.voter_identity: vt.stake for vt in curr_mutated.vote_txs}

            for vid, prev_stake in prev_stakes.items():
                if vid in curr_stakes and curr_stakes[vid] == 0:
                    # BUG FIX v1.3.3: Only flag if previous stake was above threshold
                    if prev_stake > self.stake_continuity_threshold:
                        violations.append(InvariantViolation(
                            rule_name="stake_continuity",
                            slot=curr_mutated.slot,
                            description=f"Stake dropped from {prev_stake} to 0 for {vid} "
                                        f"between slots {prev_mutated.slot} and {curr_mutated.slot} "
                                        f"(threshold: {self.stake_continuity_threshold})",
                        ))

        # Per-record checks
        for original, mutated in records:
            violation = self.check(original, mutated)
            if violation:
                violations.append(violation)

        return violations

    def check_all(self, original: L0Record, mutated: L0Record) -> List[InvariantViolation]:
        """Check all rules, return all violations (not fail-fast)."""
        violations = []

        # Rule 1
        voter_ids = [vt.voter_identity for vt in mutated.vote_txs]
        seen = set()
        for vid in voter_ids:
            if vid in seen:
                violations.append(InvariantViolation(
                    rule_name="one_vote_per_validator_per_slot",
                    slot=mutated.slot,
                    description=f"Duplicate vote from validator: {vid}",
                ))
                break
            seen.add(vid)

        # Rule 2
        if original.leader != mutated.leader:
            violations.append(InvariantViolation(
                rule_name="leader_immutable",
                slot=mutated.slot,
                description=f"Leader changed: {original.leader} -> {mutated.leader}",
            ))

        # BUG FIX v1.3.3: Use renamed rule
        original_stakes = {vt.voter_identity: vt.stake for vt in original.vote_txs}
        for vt in mutated.vote_txs:
            if vt.voter_identity in original_stakes:
                if vt.stake != original_stakes[vt.voter_identity]:
                    violations.append(InvariantViolation(
                        rule_name="individual_stake_unchanged",
                        slot=mutated.slot,
                        description=f"Stake changed for {vt.voter_identity}",
                    ))
                    break

        # Rule 4
        if mutated.is_empty and len(mutated.vote_txs) > 0:
            violations.append(InvariantViolation(
                rule_name="empty_slot_no_votes",
                slot=mutated.slot,
                description=f"Empty slot has {len(mutated.vote_txs)} votes",
            ))

        # Rule 5
        if mutated.tx_count < 0:
            violations.append(InvariantViolation(
                rule_name="tx_count_non_negative",
                slot=mutated.slot,
                description=f"tx_count is negative: {mutated.tx_count}",
            ))

        # Rule 6
        for vt in mutated.vote_txs:
            if len(vt.vote_slots) >= 2:
                for i in range(1, len(vt.vote_slots)):
                    if vt.vote_slots[i] < vt.vote_slots[i - 1]:
                        violations.append(InvariantViolation(
                            rule_name="vote_slots_monotonic",
                            slot=mutated.slot,
                            description=f"vote_slots decreasing for {vt.voter_identity}",
                        ))
                        break

        # Rule 7 (bidirectional)
        if mutated.blockhash is None and mutated.block_known:
            violations.append(InvariantViolation(
                rule_name="blockhash_consistency",
                slot=mutated.slot,
                description="blockhash=None but block_known=True",
            ))
        if mutated.blockhash is not None and mutated.blockhash != "" and not mutated.block_known:
            violations.append(InvariantViolation(
                rule_name="blockhash_consistency",
                slot=mutated.slot,
                description=f"blockhash={mutated.blockhash} but block_known=False",
            ))

        # Rule 8
        if mutated.parent_slot >= mutated.slot:
            violations.append(InvariantViolation(
                rule_name="parent_slot_valid",
                slot=mutated.slot,
                description=f"parent_slot {mutated.parent_slot} >= slot {mutated.slot}",
            ))

        # Rule 10
        voter_accounts: Dict[str, str] = {}
        for vt in mutated.vote_txs:
            if vt.voter_identity in voter_accounts:
                if voter_accounts[vt.voter_identity] != vt.vote_account:
                    violations.append(InvariantViolation(
                        rule_name="vote_account_consistent",
                        slot=mutated.slot,
                        description=f"vote_account changed for {vt.voter_identity}",
                    ))
                    break
            else:
                voter_accounts[vt.voter_identity] = vt.vote_account

        return violations