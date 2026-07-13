#!/usr/bin/env python3
"""
Audit stake_concentration and fork_count with full diagnostics.
Run: cd ~/solana && uv run python audit_features_v2.py
"""

import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, '.')

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine

extractor = L0Extractor()
l1_engine = L1Engine(total_validators=732)

start_slot = 430708850
end_slot = 430709849

# Collect distributions
records = []
stake_concs = []
fork_counts = []
vote_counts = []

for chunk in extractor.extract_slot_range(start_slot, end_slot, chunk_size=50):
    for l0 in chunk:
        l1 = l1_engine.compute(l0)
        if l1.vote_count > 0:
            records.append((l0, l1))
            stake_concs.append(l1.stake_concentration)
            fork_counts.append(l1.fork_count)
            vote_counts.append(l1.vote_count)

print("=" * 70)
print("STAKE_CONCENTRATION DISTRIBUTION")
print("=" * 70)
print(f"  n={len(stake_concs)}")
print(f"  mean={sum(stake_concs)/len(stake_concs):.6f}")
print(f"  min={min(stake_concs):.6f}")
print(f"  max={max(stake_concs):.6f}")
std = (sum((x-sum(stake_concs)/len(stake_concs))**2 for x in stake_concs)/len(stake_concs))**0.5
print(f"  std={std:.6f}")

# Most common values
sc_rounded = [round(x, 6) for x in stake_concs]
print(f"  Most common: {Counter(sc_rounded).most_common(5)}")

print("\n" + "=" * 70)
print("FORK_COUNT DISTRIBUTION")
print("=" * 70)
print(f"  n={len(fork_counts)}")
print(f"  mean={sum(fork_counts)/len(fork_counts):.2f}")
print(f"  min={min(fork_counts)}")
print(f"  max={max(fork_counts)}")
print(f"  distribution: {dict(sorted(Counter(fork_counts).items()))}")

print("\n" + "=" * 70)
print("TOP 10 ANOMALOUS SLOTS (stake_concentration)")
print("=" * 70)

# Find slots with extreme stake_concentration
sorted_by_sc = sorted(records, key=lambda x: x[1].stake_concentration, reverse=True)
for l0, l1 in sorted_by_sc[:10]:
    # Compute diagnostic values
    validator_votes = l1.validator_votes
    stakes = [(v, sum(hashes.values())) for v, hashes in validator_votes.items()]
    stakes_sorted = sorted(stakes, key=lambda x: x[1], reverse=True)
    
    largest_stake = stakes_sorted[0][1] if stakes_sorted else 0
    total_voting_stake = sum(s[1] for s in stakes)
    num_voting = len(stakes)
    
    print(f"\n  Slot {l1.slot}:")
    print(f"    stake_concentration={l1.stake_concentration:.6f}")
    print(f"    largest_validator_stake={largest_stake}")
    print(f"    total_voting_stake={total_voting_stake}")
    print(f"    num_voting_validators={num_voting}")
    print(f"    vote_count={l1.vote_count}")
    print(f"    participation={l1.validator_participation:.4f}")
    print(f"    Top 5 validators by stake:")
    for v, s in stakes_sorted[:5]:
        print(f"      {v[:20]}... = {s}")

print("\n" + "=" * 70)
print("TOP 10 FORK_COUNT SLOTS")
print("=" * 70)

sorted_by_fork = sorted(records, key=lambda x: x[1].fork_count, reverse=True)
for l0, l1 in sorted_by_fork[:10]:
    stake_weighted = l1.stake_weighted_votes
    if stake_weighted:
        total_fork_stake = sum(stake_weighted.values())
        fork_shares = sorted(
            [(h, s/total_fork_stake) for h, s in stake_weighted.items()],
            key=lambda x: x[1],
            reverse=True
        )
        print(f"\n  Slot {l1.slot}:")
        print(f"    fork_count={l1.fork_count}")
        print(f"    total_fork_stake={total_fork_stake}")
        print(f"    Largest fork share: {fork_shares[0][1]:.4f} ({fork_shares[0][0][:20]}...)")
        if len(fork_shares) > 1:
            print(f"    2nd largest: {fork_shares[1][1]:.4f} ({fork_shares[1][0][:20]}...)")
        print(f"    All fork shares:")
        for h, share in fork_shares:
            print(f"      {h[:20]}... = {share:.4f}")

print("\n" + "=" * 70)
print("SAMPLE SLOT: 430710451 (from your debug output)")
print("=" * 70)

# Find slot 430710451 if in range
for l0, l1 in records:
    if l1.slot == 430710451:
        validator_votes = l1.validator_votes
        stakes = [(v, sum(hashes.values())) for v, hashes in validator_votes.items()]
        stakes_sorted = sorted(stakes, key=lambda x: x[1], reverse=True)
        
        print(f"  vote_count={l1.vote_count}")
        print(f"  fork_count={l1.fork_count}")
        print(f"  stake_concentration={l1.stake_concentration:.6f}")
        print(f"  Top 20 validators by stake:")
        for v, s in stakes_sorted[:20]:
            print(f"    {v[:30]}... = {s}")
        break