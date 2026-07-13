#!/usr/bin/env python3
"""
Find where fork_count > 1 occurs in the full 10k range.
Run: cd ~/solana && uv run python audit_fork_range.py
"""

import sys
from pathlib import Path
sys.path.insert(0, '.')

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine

extractor = L0Extractor()
l1_engine = L1Engine(total_validators=732)

start_slot = 430708850
end_slot = 430718849

fork_slots = []

for chunk in extractor.extract_slot_range(start_slot, end_slot, chunk_size=50):
    l1_batch = l1_engine.compute_batch(chunk)
    for l1 in l1_batch:
        if l1.fork_count > 1:
            fork_slots.append((l1.slot, l1.fork_count, l1.vote_count))

print(f"Total slots with fork_count > 1: {len(fork_slots)}")
if fork_slots:
    print(f"First 20:")
    for slot, fc, vc in fork_slots[:20]:
        print(f"  slot={slot} fork_count={fc} vote_count={vc}")
    print(f"Last 20:")
    for slot, fc, vc in fork_slots[-20:]:
        print(f"  slot={slot} fork_count={fc} vote_count={vc}")
else:
    print("No slots with fork_count > 1 found in entire range.")