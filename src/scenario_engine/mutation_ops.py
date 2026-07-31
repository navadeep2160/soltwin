"""
SolTwin v10 — Mutation Operations
6 attack families, each a pure function: L0Record → mutated L0Record.

Design constraints (from your existing code):
  - VoteTx is frozen (@dataclass(frozen=True)) → use dataclasses.replace()
  - L0Record.vote_txs is a tuple → rebuild as tuple
  - All stake values are int (lamports)
  - latency_ms is float
  - vote_slots is Tuple[int, ...]
  - No YAML. No OperationIdFactory. No threading locks.
"""

import random
from dataclasses import replace
from typing import List, Tuple

from src.core.models import L0Record, VoteTx


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def _select_targets(vote_txs: Tuple[VoteTx, ...], coverage: float, rng: random.Random) -> set:
    """Select a random subset of vote_account pubkeys to target."""
    if not vote_txs or coverage <= 0:
        return set()
    n = max(1, int(len(vote_txs) * coverage))
    accounts = [tx.vote_account for tx in vote_txs]
    return set(rng.sample(accounts, min(n, len(accounts))))


def _select_high_stake_targets(vote_txs: Tuple[VoteTx, ...], coverage: float, rng: random.Random) -> set:
    """Select highest-stake validators to target (for stake concentration)."""
    if not vote_txs or coverage <= 0:
        return set()
    sorted_txs = sorted(vote_txs, key=lambda tx: tx.stake, reverse=True)
    n = max(1, int(len(sorted_txs) * coverage))
    return {tx.vote_account for tx in sorted_txs[:n]}


def _clone_vote_tx(tx: VoteTx, **overrides) -> VoteTx:
    """Immutable clone of a VoteTx with field overrides."""
    return replace(tx, **overrides)


# ------------------------------------------------------------------------------
# 1. VOTE_DELAY
# ------------------------------------------------------------------------------
def mutate_vote_delay(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """Increase latency_ms and delay vote_slot for target validators."""
    delay_ms_base = params.get("delay_ms_base", 15_000)
    delay_ms_per_slot = params.get("delay_ms_per_slot", 500)
    coverage = params.get("coverage", 0.50)

    targets = _select_targets(l0.vote_txs, coverage, rng)
    new_votes: List[VoteTx] = []

    for tx in l0.vote_txs:
        if tx.vote_account in targets:
            new_latency = tx.latency_ms + delay_ms_base + rng.randint(0, int(delay_ms_per_slot))
            new_vote_slot = tx.vote_slot + 1 if tx.vote_slot > 0 else tx.vote_slot
            new_vote_slots = tx.vote_slots + (new_vote_slot,) if tx.vote_slots else (new_vote_slot,)
            new_votes.append(_clone_vote_tx(
                tx,
                latency_ms=float(new_latency),
                vote_slot=new_vote_slot,
                vote_slots=new_vote_slots,
            ))
        else:
            new_votes.append(tx)

    return L0Record(
        slot=l0.slot,
        blockhash=l0.blockhash,
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=l0.tx_count,
        is_empty=l0.is_empty,
        block_known=l0.block_known,
        vote_txs=tuple(new_votes),
    )


# ------------------------------------------------------------------------------
# 2. TRANSACTION_CONGESTION
# ------------------------------------------------------------------------------
def mutate_transaction_congestion(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """Multiply tx_count and randomly drop votes."""
    tx_multiplier = params.get("tx_multiplier", 5.0)
    vote_drop_rate = params.get("vote_drop_rate", 0.25)

    new_tx_count = int(l0.tx_count * tx_multiplier)
    new_votes: List[VoteTx] = []

    for tx in l0.vote_txs:
        if rng.random() < vote_drop_rate:
            continue
        new_votes.append(tx)

    return L0Record(
        slot=l0.slot,
        blockhash=l0.blockhash,
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=new_tx_count,
        is_empty=l0.is_empty,
        block_known=l0.block_known,
        vote_txs=tuple(new_votes),
    )


# ------------------------------------------------------------------------------
# 3. FORK
# ------------------------------------------------------------------------------
def mutate_fork(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """Split vote hashes: some validators vote for an alternative hash."""
    split_ratio = params.get("split_ratio", 0.35)
    alt_hash = params.get("alt_hash", "fork_hash")

    if not l0.vote_txs:
        return l0

    sorted_votes = sorted(l0.vote_txs, key=lambda tx: tx.stake, reverse=True)
    n_split = max(1, int(len(sorted_votes) * split_ratio))
    split_accounts = {tx.vote_account for tx in sorted_votes[:n_split]}

    new_votes: List[VoteTx] = []
    for tx in l0.vote_txs:
        if tx.vote_account in split_accounts:
            new_votes.append(_clone_vote_tx(tx, vote_hash=alt_hash))
        else:
            new_votes.append(tx)

    return L0Record(
        slot=l0.slot,
        blockhash=l0.blockhash,
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=l0.tx_count,
        is_empty=l0.is_empty,
        block_known=l0.block_known,
        vote_txs=tuple(new_votes),
    )


# ------------------------------------------------------------------------------
# 4. STAKE_CONCENTRATION
# ------------------------------------------------------------------------------
def mutate_stake_concentration(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """
    Aggressively concentrate stake into a small validator set.
    
    Strategy: Select top N% validators by stake. Set ALL non-targets
    to 1 lamport. Redistribute the captured stake to targets proportionally.
    This GUARANTEES a detectable Gini increase regardless of starting state.
    """
    target_share = params.get("target_share", 0.80)
    coverage = params.get("coverage", 0.10)

    if not l0.vote_txs:
        return l0

    total_stake = sum(tx.stake for tx in l0.vote_txs)
    if total_stake == 0:
        return l0

    # Select targets: top 'coverage' fraction by stake
    sorted_votes = sorted(l0.vote_txs, key=lambda tx: tx.stake, reverse=True)
    n_targets = max(1, int(len(sorted_votes) * coverage))
    targets = {tx.vote_account for tx in sorted_votes[:n_targets]}

    # Phase 1: Reduce all non-targets to 1 lamport, collect the difference
    new_votes: List[VoteTx] = []
    captured_stake = 0
    
    for tx in l0.vote_txs:
        if tx.vote_account in targets:
            new_votes.append(tx)  # Keep as-is for now
        else:
            captured_stake += max(0, tx.stake - 1)
            new_votes.append(_clone_vote_tx(tx, stake=1))

    if captured_stake <= 0:
        return l0

    # Phase 2: Distribute captured stake to targets proportionally
    target_indices = [i for i, tx in enumerate(new_votes) if tx.vote_account in targets]
    if not target_indices:
        return l0

    target_stakes = [new_votes[i].stake for i in target_indices]
    target_sum = sum(target_stakes)
    
    for idx in target_indices:
        tx = new_votes[idx]
        if target_sum > 0:
            share = tx.stake / target_sum
            bonus = int(captured_stake * share)
            new_votes[idx] = _clone_vote_tx(tx, stake=tx.stake + bonus)

    return L0Record(
        slot=l0.slot,
        blockhash=l0.blockhash,
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=l0.tx_count,
        is_empty=l0.is_empty,
        block_known=l0.block_known,
        vote_txs=tuple(new_votes),
    )

# ------------------------------------------------------------------------------
# 5. LEADER_FAILURE
# ------------------------------------------------------------------------------
def mutate_leader_failure(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """Zero out block metadata and all votes (empty slot)."""
    return L0Record(
        slot=l0.slot,
        blockhash="",
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=0,
        is_empty=True,
        block_known=l0.block_known,
        vote_txs=(),
    )


# ------------------------------------------------------------------------------
# 6. PARTICIPATION_DROP
# ------------------------------------------------------------------------------
def mutate_participation_drop(l0: L0Record, params: dict, rng: random.Random) -> L0Record:
    """Randomly drop a percentage of vote transactions."""
    drop_rate = params.get("drop_rate", 0.20)

    new_votes: List[VoteTx] = []
    for tx in l0.vote_txs:
        if rng.random() >= drop_rate:
            new_votes.append(tx)

    is_empty = (l0.blockhash == "" or l0.blockhash is None) and len(new_votes) == 0

    return L0Record(
        slot=l0.slot,
        blockhash=l0.blockhash,
        parent_slot=l0.parent_slot,
        block_time=l0.block_time,
        leader=l0.leader,
        tx_count=l0.tx_count,
        is_empty=is_empty,
        block_known=l0.block_known,
        vote_txs=tuple(new_votes),
    )


# ------------------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------------------
MUTATION_REGISTRY = {
    "VOTE_DELAY": mutate_vote_delay,
    "TRANSACTION_CONGESTION": mutate_transaction_congestion,
    "FORK": mutate_fork,
    "STAKE_CONCENTRATION": mutate_stake_concentration,
    "LEADER_FAILURE": mutate_leader_failure,
    "PARTICIPATION_DROP": mutate_participation_drop,
}


def apply_mutation(l0: L0Record, family_name: str, severity: str, seed: int) -> L0Record:
    """Apply a named mutation at given severity with deterministic seed."""
    from src.scenario_engine.attack_catalog import CATALOG, SEVERITIES

    if family_name not in CATALOG:
        raise ValueError(f"Unknown family: {family_name}")
    if severity not in SEVERITIES:
        raise ValueError(f"Unknown severity: {severity}. Use {SEVERITIES}")

    params = CATALOG[family_name].params[severity]
    rng = random.Random(seed)
    mutator = MUTATION_REGISTRY[family_name]
    return mutator(l0, params, rng)