#!/usr/bin/env python3
"""
Inspect vote hashes around the fork transition.
Run: cd ~/solana && uv run python audit_hashes.py
"""

import sys
from pathlib import Path
sys.path.insert(0, '.')

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine

extractor = L0Extractor()
l1_engine = L1Engine(total_validators=732)

# Inspect slots around the transition
start_slot = 430710440
end_slot = 430710460

print(f"{'Slot':>10} | {'Votes':>5} | {'Forks':>5} | {'Hash Prefix':>20} | {'Hash Pattern'}")
print("-" * 70)

for chunk in extractor.extract_slot_range(start_slot, end_slot, chunk_size=50):
    l1_batch = l1_engine.compute_batch(chunk)
    for l0, l1 in zip(chunk, l1_batch):
        if l1.stake_weighted_votes:
            hashes = list(l1.stake_weighted_votes.keys())
            first_hash = hashes[0][:20] if hashes[0] else "None"
            # Detect pattern
            pattern = "placeholder" if all(c in '0123456789abcdef' for c in hashes[0][:20]) and len(set(hashes[0][:10])) < 5 else "normal"
            print(f"{l1.slot:>10} | {l1.vote_count:>5} | {l1.fork_count:>5} | {first_hash:>20} | {pattern}")
            if l1.fork_count > 1:
                for i, h in enumerate(hashes[:3]):
                    print(f"  Fork {i+1}: {h[:40]}...")