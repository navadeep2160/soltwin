"""
SolTwin v10 — Protocol Invariant Checker
Extracted and simplified from your v1.3.3 checker.

Changes from original:
  - Added allow_stake_changes flag for STAKE_CONCENTRATION attacks
  - Removed sequence checks (per-slot only; sequence validation done by caller)
  - Returns (passed: bool, reason: str) instead of raising exceptions
  - Pure functions, no state
"""

from typing import Tuple

from src.core.models import L0Record, VoteTx


# ------------------------------------------------------------------------------
# Single-Slot Rules
# ------------------------------------------------------------------------------
def _check_one_vote_per_validator(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 1: No duplicate vote_account within a slot."""
    accounts = [tx.vote_account for tx in mutated.vote_txs]
    if len(accounts) != len(set(accounts)):
        return False, "duplicate vote_account in slot"
    return True, ""


def _check_leader_unchanged(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 2: Leader pubkey must not change."""
    if original.leader and mutated.leader and original.leader != mutated.leader:
        return False, "leader changed"
    return True, ""


def _check_stake_unchanged(original: L0Record, mutated: L0Record, allow_stake_changes: bool) -> Tuple[bool, str]:
    """Rule 3: Individual stake unchanged for remaining validators (unless allowed)."""
    if allow_stake_changes:
        return True, ""
    orig_stakes = {tx.vote_account: tx.stake for tx in original.vote_txs}
    for tx in mutated.vote_txs:
        if tx.vote_account in orig_stakes and tx.stake != orig_stakes[tx.vote_account]:
            return False, f"stake changed for {tx.vote_account}"
    return True, ""


def _check_empty_slot_no_votes(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 4: Empty slot must have zero votes."""
    if mutated.is_empty and len(mutated.vote_txs) > 0:
        return False, "empty slot has votes"
    return True, ""


def _check_tx_count_non_negative(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 5: tx_count must be >= 0."""
    if mutated.tx_count < 0:
        return False, "negative tx_count"
    return True, ""


def _check_vote_slots_monotonic(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 6: vote_slots must be monotonic within each vote."""
    for tx in mutated.vote_txs:
        if tx.vote_slots:
            slots = list(tx.vote_slots)
            if slots != sorted(slots):
                return False, f"non-monotonic vote_slots for {tx.vote_account}"
    return True, ""


def _check_blockhash_consistency(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 7: If blockhash changed, it must not be empty unless is_empty."""
    if mutated.blockhash == "" and not mutated.is_empty and mutated.block_known:
        return False, "missing blockhash on non-empty slot"
    return True, ""


def _check_parent_slot_valid(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 8: parent_slot must be < current slot."""
    if mutated.parent_slot >= mutated.slot and mutated.slot > 0:
        return False, "parent_slot >= current slot"
    return True, ""


def _check_vote_account_consistent(original: L0Record, mutated: L0Record) -> Tuple[bool, str]:
    """Rule 9: vote_account must not be empty."""
    for tx in mutated.vote_txs:
        if not tx.vote_account:
            return False, "empty vote_account"
    return True, ""


# ------------------------------------------------------------------------------
# Main Entry Point
# ------------------------------------------------------------------------------
def check_invariants(
    original: L0Record,
    mutated: L0Record,
    allow_stake_changes: bool = False,
) -> Tuple[bool, str]:
    """
    Check all single-slot invariants.

    Args:
        original: The healthy L0Record before mutation.
        mutated: The L0Record after mutation.
        allow_stake_changes: Set True for STAKE_CONCENTRATION attacks.

    Returns:
        (passed, reason) — if passed is False, reason explains which rule broke.
    """
    rules = [
        _check_one_vote_per_validator,
        _check_leader_unchanged,
        lambda o, m: _check_stake_unchanged(o, m, allow_stake_changes),
        _check_empty_slot_no_votes,
        _check_tx_count_non_negative,
        _check_vote_slots_monotonic,
        _check_blockhash_consistency,
        _check_parent_slot_valid,
        _check_vote_account_consistent,
    ]

    for rule in rules:
        passed, reason = rule(original, mutated)
        if not passed:
            return False, reason

    return True, ""