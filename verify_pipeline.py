"""SolTwin v9.1 — Diagnostic Pipeline Verification
Tests L0 -> L1 -> L2 -> S0-S4 -> Evidence end-to-end.
Lightweight diagnostics for 10k+ slot calibration runs.
"""

import logging
import math
import statistics
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s"
)

from src.l0.extractor import L0Extractor
from src.l1.engine import L1Engine
from src.l1.delta import L1Delta
from src.l1.qa import L1QA
from src.l2.fast_builder import L2FastBuilder
from src.l2.slow_engine import L2SlowEngine
from src.detection.rule_based import RuleDetector
from src.detection.evidence_model import EvidenceModel
from src.feature_store.registry import FeatureRegistry
from src.dataset_builder.baseline_loader import BaselineLoader  #

# =============================================================================
# CONFIGURATION
# =============================================================================

TEST_SLOT_COUNT = 10000
VERBOSE = False

# =============================================================================
# HELPERS
# =============================================================================

def safe_stdev(values: List[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    return statistics.stdev(values)

def safe_percentile(sorted_values: List[float], p: float) -> Optional[float]:
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, max(0, math.floor((len(sorted_values) - 1) * p)))
    return sorted_values[idx]

def safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return statistics.mean(values)

# =============================================================================
# MAIN
# =============================================================================

print("=" * 70)
print("SOLTWIN v9.1 — DIAGNOSTIC VERIFICATION")
print("=" * 70)

t_start = time.perf_counter()

ext = L0Extractor()
l1_engine = L1Engine()
l1_delta = L1Delta()
l1_qa = L1QA()
l2_builder = L2FastBuilder()
l2_slow = L2SlowEngine()
detector = RuleDetector()
evidence_model = EvidenceModel()
registry = FeatureRegistry()

if VERBOSE:
    print("\n" + "=" * 70)
    print("PHASE 2: FEATURE REGISTRY CONFIGURATION")
    print("=" * 70)
    for name, spec in registry.get_all_specs().items():
        print(f"\n  {name}:")
        print(f"    window_size={spec.window_size}, warmup={spec.warmup_samples}")
        print(f"    thresholds: warning_z={spec.warning_z}, attack_z={spec.attack_z}, critical_z={spec.critical_z}")
        print(f"    direction={spec.direction}, equation={spec.equation}, units={spec.units}")

first_dense = ext.get_first_dense_slot(min_votes=500)
if first_dense is None:
    print("ERROR: No dense slot region found.")
    ext.close()
    exit(1)

test_min = first_dense
test_max = test_min + TEST_SLOT_COUNT - 1

print(f"\n{'='*70}")
print(f"PHASE 3: PROCESSING {TEST_SLOT_COUNT} SLOTS")
print(f"{'='*70}")
print(f"Slot range: {test_min} - {test_max} (inclusive)")

stake_map = ext.get_stake_map()
print(f"Total validators: {len(stake_map)}")
l2_builder.init_validators(stake_map)
l1_engine.set_total_validators(len(stake_map))

# Per-feature tracking with safe source mapping
feature_stats: Dict[str, Dict] = defaultdict(lambda: {
    "warmup": 0,
    "rolling": 0,
    "historical": 0,
    "unknown": 0,
    "z_scores": [],
    "values": [],
})

stage_counts = {"S0": 0, "S1": 0, "S2": 0, "S3": 0, "S4": 0}
stage_transitions = defaultdict(int)
prev_stage = "S0"

# Timing: properly measured per-phase
timings = {
    "chunk_overhead": 0.0,
    "l1_compute": 0.0,
    "delta": 0.0,
    "l2": 0.0,
    "detection": 0.0,
}

qa_passed = 0
qa_failed = 0
non_s0_slots: List[Dict] = []
evidence_count = 0

total = 0
l1_records = []
stages = [] 
for chunk in ext.extract_slot_range(start_slot=test_min, end_slot=test_max, chunk_size=50):
    t_chunk_start = time.perf_counter()
    
    t_l1_start = time.perf_counter()
    l1_batch = l1_engine.compute_batch(chunk)
    l1_records.extend(l1_batch)
    t_l1 = time.perf_counter()
    
    for l0, l1 in zip(chunk, l1_batch):
        t_delta_start = time.perf_counter()
        deltas = l1_delta.compute(l1)
        t_delta = time.perf_counter()
        
        t_l2_start = time.perf_counter()
        l2 = l2_builder.compute(l1)
        l2 = l2_slow.enrich(l2)
        t_l2 = time.perf_counter()
        
        t_detect_start = time.perf_counter()
        result = detector.detect(l1, l2, deltas)
        evidence = evidence_model.from_rule_result(result, l1, l2)
        if evidence:
            evidence_count += 1
        t_detect = time.perf_counter()
        
        timings["delta"] += t_delta - t_delta_start
        timings["l2"] += t_l2 - t_l2_start
        timings["detection"] += t_detect - t_detect_start
        
        stage_counts[result.stage] += 1
        stage_transitions[(prev_stage, result.stage)] += 1
        prev_stage = result.stage
        stages.append(result.stage) 
        
        is_valid, errors = l1_qa.validate(l1)
        if is_valid:
            qa_passed += 1
        else:
            qa_failed += 1
        
        for feature, delta in deltas.items():
            fs = feature_stats[feature]
            canonical = registry.map_source(delta.baseline.source)
            fs[canonical] += 1
            fs["values"].append(delta.value)
            if delta.z_score is not None:
                fs["z_scores"].append(delta.z_score)
        
        if result.stage != "S0":
            non_s0_slots.append({
                "slot": l1.slot,
                "stage": result.stage,
                "rules": result.triggered_rules,
                "vote_count": l1.vote_count,
                "participation": l1.validator_participation,
            })
        
        total += 1
    
    t_chunk_end = time.perf_counter()
    chunk_total = t_chunk_end - t_chunk_start
    chunk_known = (t_l1 - t_l1_start)
    timings["chunk_overhead"] += chunk_total - chunk_known
    timings["l1_compute"] += t_l1 - t_l1_start

t_total = time.perf_counter() - t_start

print(f"\n{'='*70}")
print("PHASE 4: STAGE DISTRIBUTION")
print(f"{'='*70}")
for stage, count in sorted(stage_counts.items()):
    pct = count / total * 100 if total > 0 else 0
    print(f"  {stage}: {count:5d} slots ({pct:5.1f}%)")

print(f"\n{'='*70}")
print("PHASE 5: QA RESULTS")
print(f"{'='*70}")
print(f"  Passed: {qa_passed}/{total}")
print(f"  Failed: {qa_failed}/{total}")

print(f"\n{'='*70}")
print("PHASE 6: TIMING")
print(f"{'='*70}")
print(f"  Total time:       {t_total:.2f}s")
print(f"  Slots/sec:        {total / t_total:.1f}")
measured_total = sum(timings.values())
print(f"  Chunk overhead:   {timings['chunk_overhead']:.2f}s ({timings['chunk_overhead']/measured_total*100:.1f}%)  [generator+iteration]")
print(f"  L1 Compute:       {timings['l1_compute']:.2f}s ({timings['l1_compute']/measured_total*100:.1f}%)")
print(f"  L1 Delta:         {timings['delta']:.2f}s ({timings['delta']/measured_total*100:.1f}%)")
print(f"  L2 Build:         {timings['l2']:.2f}s ({timings['l2']/measured_total*100:.1f}%)")
print(f"  Detection:        {timings['detection']:.2f}s ({timings['detection']/measured_total*100:.1f}%)")
print(f"  Evidence count:   {evidence_count}")

print(f"\n{'='*70}")
print("PHASE 7: PER-FEATURE DELTA ANALYSIS")
print(f"{'='*70}")

for feature, fs in sorted(feature_stats.items()):
    print(f"\n  {feature}:")
    print(f"    WARMUP:     {fs['warmup']:5d} slots")
    print(f"    ROLLING:    {fs['rolling']:5d} slots")
    print(f"    HISTORICAL: {fs['historical']:5d} slots")
    if fs["unknown"] > 0:
        print(f"    UNKNOWN:    {fs['unknown']:5d} slots  <-- CHECK THIS")
    
    z_scores = fs["z_scores"]
    if z_scores:
        z_sorted = sorted(z_scores)
        z_abs = [abs(z) for z in z_scores]
        print(f"    z-scores:  n={len(z_scores)}, mean={safe_mean(z_scores):.3f}, std={safe_stdev(z_scores):.3f}")
        print(f"    z-range:   [{min(z_scores):.2f}, {max(z_scores):.2f}]")
        print(f"    |z|>2:     {sum(1 for z in z_abs if z > 2):5d} ({sum(1 for z in z_abs if z > 2)/len(z_scores)*100:.1f}%)")
        print(f"    |z|>3:     {sum(1 for z in z_abs if z > 3):5d} ({sum(1 for z in z_abs if z > 3)/len(z_scores)*100:.1f}%)")
        print(f"    |z|>4:     {sum(1 for z in z_abs if z > 4):5d} ({sum(1 for z in z_abs if z > 4)/len(z_scores)*100:.1f}%)")
        print(f"    z_p01:     {safe_percentile(z_sorted, 0.01):.2f}")
        print(f"    z_p99:     {safe_percentile(z_sorted, 0.99):.2f}")

print(f"\n{'='*70}")
print("PHASE 8: BASELINE STATUS & WINDOW FILL")
print(f"{'='*70}")

delta_diagnostics = l1_delta.get_diagnostics()

for feature, diag in delta_diagnostics.items():
    status = "READY" if diag["ready"] else "WARMUP"
    fill_pct = diag.get("window_fill_pct", 0.0)
    samples = diag.get("samples", 0)
    window_size = diag.get("window_size", 0)
    
    print(f"  {feature:25s} {status:6s}  samples={samples:4d}/{window_size:5d}  "
          f"fill={fill_pct:.1f}%  source={diag['baseline_source']}")

print(f"\n{'='*70}")
print(f"PHASE 9: NON-S0 SLOTS ({len(non_s0_slots)} slots)")
print(f"{'='*70}")
for d in non_s0_slots[:20]:
    print(f"  Slot {d['slot']} -> {d['stage']}  rules={d['rules']}  "
          f"votes={d['vote_count']}  participation={d['participation']:.3f}")

if len(non_s0_slots) > 20:
    print(f"  ... and {len(non_s0_slots) - 20} more")

all_rules = [rule for d in non_s0_slots for rule in d["rules"]]
if all_rules:
    print(f"\n{'='*70}")
    print("RULE FREQUENCY")
    print(f"{'='*70}")
    for rule, count in Counter(all_rules).most_common():
        print(f"  {count:3d}x  {rule}")

print(f"\n{'='*70}")
print("PHASE 10: EMPIRICAL DISTRIBUTIONS (for threshold calibration)")
print(f"{'='*70}")

vc = feature_stats["vote_count"]["values"]
vc_nonzero = [v for v in vc if v > 0]
if vc_nonzero:
    vc_sorted = sorted(vc_nonzero)
    mean_vc = safe_mean(vc_nonzero)
    std_vc = safe_stdev(vc_nonzero)
    print(f"\n  vote_count:")
    print(f"    n={len(vc_nonzero)}, mean={mean_vc:.1f}, std={std_vc:.1f}")
    print(f"    min={min(vc_nonzero)}, max={max(vc_nonzero)}")
    if std_vc:
        p01 = safe_percentile(vc_sorted, 0.01)
        p05 = safe_percentile(vc_sorted, 0.05)
        p95 = safe_percentile(vc_sorted, 0.95)
        p99 = safe_percentile(vc_sorted, 0.99)
        print(f"    p01={p01:.0f} (z={(p01-mean_vc)/std_vc:.2f})")
        print(f"    p05={p05:.0f} (z={(p05-mean_vc)/std_vc:.2f})")
        print(f"    p95={p95:.0f} (z={(p95-mean_vc)/std_vc:.2f})")
        print(f"    p99={p99:.0f} (z={(p99-mean_vc)/std_vc:.2f})")

vp = feature_stats["validator_participation"]["values"]
vp_nonzero = [v for v in vp if v > 0]
if vp_nonzero:
    vp_sorted = sorted(vp_nonzero)
    mean_vp = safe_mean(vp_nonzero)
    std_vp = safe_stdev(vp_nonzero)
    print(f"\n  validator_participation:")
    print(f"    n={len(vp_nonzero)}, mean={mean_vp:.4f}, std={std_vp:.4f}")
    print(f"    min={min(vp_nonzero):.4f}, max={max(vp_nonzero):.4f}")

sc = feature_stats["stake_concentration"]["values"]
sc_nonzero = [s for s in sc if s > 0]
if sc_nonzero:
    sc_sorted = sorted(sc_nonzero)
    mean_sc = safe_mean(sc_nonzero)
    std_sc = safe_stdev(sc_nonzero)
    print(f"\n  stake_concentration:")
    print(f"    n={len(sc_nonzero)}, mean={mean_sc:.6f}, std={std_sc:.6f}")
    print(f"    min={min(sc_nonzero):.6f}, max={max(sc_nonzero):.6f}")

print(f"\n{'='*70}")
print("PHASE 11: STAGE TRANSITIONS")
print(f"{'='*70}")
for (from_stage, to_stage), count in sorted(stage_transitions.items()):
    print(f"  {from_stage} -> {to_stage}: {count:5d}")

l2_builder.reset()
detector.reset()
evidence_model.reset()
ext.close()

print(f"\n{'='*70}")
print("PHASE 12: BASELINE BUILDER")
print(f"{'='*70}")
from src.dataset_builder.baseline_builder import BaselineBuilder

baseline_builder = BaselineBuilder(
    output_dir="data/baselines",
    config_path="config/baseline_builder.yaml"
)

baseline_builder.add_records(l1_records)

baseline_paths = baseline_builder.build_all(
    baseline_id="baseline_v1.0_10k_test",
    reference_dataset="soltwin_10k_slots_430708850_430718849",
    epoch_range=(0, 0),
)

print(f"\nBuilt {len(baseline_paths)} baseline files")
for p in baseline_paths:
    print(f"  {p.name}")

# Validate
is_valid, errors = baseline_builder.validate("baseline_v1.0_10k_test")
print(f"\nBaseline Validation: {'PASS' if is_valid else 'FAIL'}")


print(f"\n{'='*70}")
print("PHASE 13: DATASET BUILDER")
print(f"{'='*70}")
from src.dataset_builder import DatasetBuilder, DatasetLoader
from src.dataset_builder.baseline_loader import BaselineLoader

# Build dataset from L1 records + stages + baselines
dataset_builder = DatasetBuilder(
    dataset_id="healthy_v1.0_10k",
    baseline_id="baseline_v1.0_10k_test",
    baseline_loader=BaselineLoader("data/baselines"),
    split_strategy="temporal",
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    output_dir="data/training_datasets",
)

dataset_builder.set_versions(
    feature_registry_version="features_v1.0",
    rule_registry_version="rules_v1.0",
    l1_engine_version="l1_v2.1",
    l2_builder_version="l2_v2.1",
    git_commit="abc123",
)

# Add all L1 records with their stages
for l1, stage in zip(l1_records, stages):
    dataset_builder.add_record(
        l1_record=l1,
        stage=stage,
        triggered_rules=[],
        graph_snapshot_id=None,
    )

# Build dataset
paths = dataset_builder.build()

print(f"\nDataset built: {paths}")

# Load and verify
dataset_loader = DatasetLoader("data/training_datasets")
manifest = dataset_loader.load_manifest("healthy_v1.0_10k")
print(f"\nDataset Manifest:")
print(f"  Samples: {manifest['total_samples']}")
print(f"  Splits: train={manifest['train_slots']}, val={manifest['val_slots']}, test={manifest['test_slots']}")
print(f"  Anomalies: {manifest['anomaly_count']}, Healthy: {manifest['healthy_count']}")
print(f"  Stages: {manifest['stage_distribution']}")
print(f"\n{'='*70}")
print("DIAGNOSTIC COMPLETE")
print(f"{'='*70}")

print("\n" + "=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)
print("  1. For 10k slot run: set TEST_SLOT_COUNT = 100000")
print("  2. Check |z|>2 counts — should be ~5% on healthy data")
print("  3. If UNKNOWN baseline sources appear, fix SOURCE_MAP in registry")
print("  4. Use empirical p01/p99 to calibrate FeatureRegistry thresholds")
print("  5. Next: Build Baseline Builder (Bible Stage 5) for historical baselines")