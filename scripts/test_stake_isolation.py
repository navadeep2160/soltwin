#!/usr/bin/env python3
"""Direct test of STAKE_CONCENTRATION mutation in isolation."""

import sys
from pathlib import Path
PROJECT_ROOT = Path("/home/navadeep2160/solana")
sys.path.insert(0, str(PROJECT_ROOT))

import random
from src.core.models import L0Record, VoteTx
from src.l1.engine import L1Engine
from src.scenario_engine.mutation_ops import mutate_stake_concentration

# Build a synthetic L0Record with 10 validators, varying stakes
total_stake = 1_000_000
stakes = [500_000, 200_000, 150_000, 80_000, 40_000, 15_000, 8_000, 4_000, 2_000, 1_000]
votes = []
for i, s in enumerate(stakes):
    votes.append(VoteTx(
        voter_identity=f"val_{i}",
        vote_account=f"acct_{i}",
        vote_slots=(100,),
        vote_hash="hash_A",
        stake=s,
        latency_ms=100.0,
        confirmation_status="finalized",
        skip_rate=0.0,
        vote_slot=100,
    ))

l0 = L0Record(
    slot=101,
    blockhash="abc123",
    parent_slot=100,
    block_time=1_000_000,
    leader="val_0",
    tx_count=100,
    is_empty=False,
    block_known=True,
    vote_txs=tuple(votes),
)

# Compute baseline L1
l1_engine = L1Engine(total_validators=10, total_network_stake=total_stake)
baseline = l1_engine.compute(l0)

print("=" * 60)
print("BASELINE")
print("=" * 60)
print(f"  vote_count:          {baseline.vote_count}")
print(f"  stake_concentration: {baseline.stake_concentration:.6f}")
print(f"  voting_set_gini:     {baseline.voting_set_gini:.6f}")
print(f"  Stake distribution:  {[tx.stake for tx in l0.vote_txs]}")

# Test SEVERE mutation
params = {"target_share": 0.80, "coverage": 0.10}
rng = random.Random(42)
mutated = mutate_stake_concentration(l0, params, rng)

mutated_l1 = l1_engine.compute(mutated)

print("\n" + "=" * 60)
print("AFTER STAKE_CONCENTRATION (SEVERE)")
print("=" * 60)
print(f"  vote_count:          {mutated_l1.vote_count}")
print(f"  stake_concentration: {mutated_l1.stake_concentration:.6f}")
print(f"  voting_set_gini:     {mutated_l1.voting_set_gini:.6f}")
print(f"  Stake distribution:  {[tx.stake for tx in mutated.vote_txs]}")

print("\n" + "=" * 60)
print("DELTA")
print("=" * 60)
print(f"  Gini:    {baseline.voting_set_gini:.6f} → {mutated_l1.voting_set_gini:.6f} (Δ{mutated_l1.voting_set_gini - baseline.voting_set_gini:+.6f})")
print(f"  Concentration: {baseline.stake_concentration:.6f} → {mutated_l1.stake_concentration:.6f}")