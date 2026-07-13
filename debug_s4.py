#!/usr/bin/env python3
"""
Debug S4 slots with exact same loop structure as verify_pipeline.py
Run: cd ~/solana && uv run python debug_s4_v3.py
"""

import sys
from pathlib import Path
sys.path.insert(0, '.')

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.l1.delta import L1Delta
from src.l2.fast_builder import L2FastBuilder
from src.l2.slow_engine import L2SlowEngine
from src.detection.rule_based import RuleDetector
from src.feature_store.registry import FeatureRegistry

# Initialize exactly like verify_pipeline.py
ext = L0Extractor()
l1_engine = L1Engine()
l1_delta = L1Delta()
l2_builder = L2FastBuilder()
l2_slow = L2SlowEngine()
detector = RuleDetector()
registry = FeatureRegistry()

stake_map = ext.get_stake_map()
l2_builder.init_validators(stake_map)
l1_engine.set_total_validators(len(stake_map))

test_min = 430708850
test_max = 430709960  # Extended to include S4 region
PRINT_FROM = 430709930

print(f"{'Slot':>10} | {'Votes':>5} | {'Blk':>3} | {'empty':>5} | {'consec':>6} | {'rate':>6} | {'Stage':>5} | {'Rules':>30}")
print("-" * 90)

for chunk in ext.extract_slot_range(start_slot=test_min, end_slot=test_max, chunk_size=50):
    l1_batch = l1_engine.compute_batch(chunk)
    
    for l0, l1 in zip(chunk, l1_batch):
        deltas = l1_delta.compute(l1)
        l2 = l2_builder.compute(l1)
        l2 = l2_slow.enrich(l2)
        result = detector.detect(l1, l2, deltas)
        
        if l1.slot >= PRINT_FROM:
            has_block = "Y" if l0.blockhash else "N"
            rules_str = ",".join(result.triggered_rules) if result.triggered_rules else "NONE"
            print(f"{l1.slot:>10} | {l1.vote_count:>5} | {has_block:>3} | {l1.empty_slot:>5} | "
                  f"{l1.consecutive_empty:>6} | {l1.empty_slot_rate:>6.3f} | {result.stage:>5} | {rules_str:>30}")

print(f"\n_empty_window.maxlen = {l1_engine._empty_window.maxlen}")
print(f"_consecutive_empty_count = {l1_engine._consecutive_empty_count}")