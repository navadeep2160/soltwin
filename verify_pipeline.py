#!/usr/bin/env python3
import sys, glob
sys.path.insert(0, "/home/navadeep2160/solana")

import pandas as pd
from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.graph.subgraph_builder import SubgraphBuilder
import time

print("=" * 60)
print("SOLTWIN v9.1 — LIVE DATA VERIFICATION")
print("=" * 60)

# PHASE 0: Find actual latest slot with vote data
RAW_DIR = "/mnt/d/soltwin-data/raw"
vote_files = glob.glob(f"{RAW_DIR}/votes/*.parquet")
vote_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]) if "batch" in x else 0, reverse=True)

latest_slot = 0
for f in vote_files[:10]:
    try:
        df = pd.read_parquet(f)
        if 'slot' in df.columns and len(df) > 0:
            max_in_file = int(df['slot'].max())
            if max_in_file > latest_slot:
                latest_slot = max_in_file
    except:
        pass

print(f"\n[PHASE 0] Latest slot with votes: {latest_slot}")

safe_end = latest_slot - 50
safe_start = safe_end - 100

# PHASE 1: L0
t0 = time.perf_counter()
extractor = L0Extractor(use_paths_yaml=False)
bounds = extractor.get_vote_bounds()
print(f"\n[PHASE 1] L0 Extraction")
print(f"  Extractor bounds: {bounds}")
print(f"  Safe query range: {safe_start} - {safe_end}")

slots = []
for chunk in extractor.extract_slot_range(start_slot=safe_start, end_slot=safe_end, chunk_size=50):
    slots.extend(chunk)
t1 = time.perf_counter()

print(f"  Extracted: {len(slots)} L0 records")
print(f"  Time: {t1-t0:.2f}s")

if not slots:
    print("  ERROR: Zero L0 records.")
    exit(1)

has_votes = sum(1 for s in slots if hasattr(s, 'vote_txs') and s.vote_txs)
print(f"  Slots with vote_txs: {has_votes}/{len(slots)}")

# PHASE 2: L1
tv = extractor.get_total_validators()
ts = extractor.get_total_network_stake()
engine = L1Engine(total_validators=tv, total_network_stake=ts)
l1_records = engine.compute_batch(slots)
t2 = time.perf_counter()

print(f"\n[PHASE 2] L1 Feature Computation")
print(f"  Records: {len(l1_records)}")
print(f"  Time: {t2-t1:.2f}s")

sample = l1_records[-1]
print(f"\n  Sample slot {sample.slot}:")
print(f"    vote_count={sample.vote_count}")
print(f"    latency_mean={sample.latency_mean:.1f}ms")
print(f"    latency_p95={sample.latency_p95:.1f}ms")
print(f"    validator_participation={sample.validator_participation:.3f}")
print(f"    missing_validator_count={sample.missing_validator_count}")
print(f"    voting_set_gini={sample.voting_set_gini:.4f}")

# PHASE 3: Subgraph
builder = SubgraphBuilder()
graph = builder.build(slots[-1], l1_records[-1])
t3 = time.perf_counter()

print(f"\n[PHASE 3] Subgraph Building")
print(f"  Nodes: {graph.num_nodes}")
print(f"  Edges: {graph.edge_index.shape[1]}")
print(f"  Time: {t3-t2:.3f}s")

# VERDICT
print(f"\n{'='*60}")
print("VERDICT")
print(f"{'='*60}")
checks = [
    ("L0 extraction", len(slots) > 0),
    ("L1 computation", len(l1_records) > 0),
    ("Vote count > 0", sample.vote_count > 0),
    ("Latency non-zero", sample.latency_mean > 0),
    ("Participation > 50%", sample.validator_participation > 0.5),
    ("Graph nodes > 10", graph.num_nodes > 10),
    ("Graph edges > 0", graph.edge_index.shape[1] > 0),
]
for name, passed in checks:
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}")
overall = all(p for _, p in checks)
print(f"\n  OVERALL: {'ALL CHECKS PASSED' if overall else 'SOME CHECKS FAILED'}")

extractor.close()
