"""SolTwin v9.1 — Vote Delay Debug Script v2
Fixed class discovery to exclude result/overlay classes.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("vote_delay_debug")

# ------------------------------------------------------------------
# STEP 0: Auto-discover modules
# ------------------------------------------------------------------
import importlib
import inspect
import pkgutil

def find_classes(module, hints: list, exclude_hints: list = None, require_methods: list = None):
    """Find classes matching hints, with optional method requirements."""
    results = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if not any(h.lower() in name.lower() for h in hints):
            continue
        if exclude_hints and any(eh.lower() in name.lower() for eh in exclude_hints):
            continue
        if require_methods and not all(hasattr(obj, m) and callable(getattr(obj, m)) for m in require_methods):
            continue
        sig = inspect.signature(obj.__init__)
        params = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]
        results.append((name, obj, len(params)))
    return results

exec_path = Path("src/scenario_engine/execution")
modules = {}
for _, modname, _ in pkgutil.iter_modules([str(exec_path)]):
    full_name = f"src.scenario_engine.execution.{modname}"
    try:
        modules[modname] = importlib.import_module(full_name)
    except:
        pass

# Find L0OverlayEngine (must have .apply method, not be a result class)
L0OverlayEngine = None
for name, cls, n_params in find_classes(
    modules["l0_overlay"], 
    ["overlay"], 
    exclude_hints=["result", "log", "record"],
    require_methods=["apply"]
):
    L0OverlayEngine = cls
    logger.info(f"📋 L0OverlayEngine = {name} (params={n_params})")
    break

if not L0OverlayEngine:
    logger.error("❌ L0OverlayEngine not found")
    sys.exit(1)

# Find other classes
ScenarioScheduler = None
ScenarioDefinition = None
ScheduledOperation = None
L0Reconstructor = None

for name, cls, n_params in find_classes(modules["scenario_scheduler"], ["schedul"], exclude_hints=["defin", "operation"]):
    ScenarioScheduler = cls
    logger.info(f"📋 ScenarioScheduler = {name}")

for name, cls, n_params in find_classes(modules["scenario_scheduler"], ["defin"]):
    ScenarioDefinition = cls
    logger.info(f"📋 ScenarioDefinition = {name}")

for name, cls, n_params in find_classes(modules["scenario_scheduler"], ["operation"]):
    ScheduledOperation = cls
    logger.info(f"📋 ScheduledOperation = {name}")

for name, cls, n_params in find_classes(modules["l0_reconstructor"], ["reconstruct"], exclude_hints=["log"]):
    L0Reconstructor = cls
    logger.info(f"📋 L0Reconstructor = {name}")

# Operation registry
operation_registry = {}
for name, obj in inspect.getmembers(modules["protocol_operations"], inspect.isclass):
    if name != "ProtocolOperation" and hasattr(obj, "apply") and callable(getattr(obj, "apply", None)):
        operation_registry[name] = obj
        logger.info(f"📋 Registered operation: {name}")

# ------------------------------------------------------------------
# STEP 1: Load L0 and schedule vote_delay
# ------------------------------------------------------------------
from src.dataset_builder.l0_layer_loader import load_l0_layer

records, stake_map, leader_map = load_l0_layer("data/training_datasets/healthy_v1.0_10k", max_slots=100)
logger.info(f"Loaded {len(records)} records, {sum(len(r.vote_txs) for r in records)} votes")

scheduler = ScenarioScheduler()
apply_sig = inspect.signature(L0OverlayEngine().apply)
apply_params = [p for p in apply_sig.parameters if p not in ("self", "args", "kwargs")]
logger.info(f"📋 L0OverlayEngine.apply() params: {apply_params}")

def_sig = inspect.signature(ScenarioDefinition.__init__)
def_fields = [p for p in def_sig.parameters if p not in ("self", "args", "kwargs")]

kwargs = {}
if "scenario_id" in def_fields: kwargs["scenario_id"] = "test_vote_delay"
if "family" in def_fields: kwargs["family"] = "vote_delay"
if "severity" in def_fields: kwargs["severity"] = "moderate"
if "start_slot" in def_fields: kwargs["start_slot"] = records[0].slot
if "end_slot" in def_fields: kwargs["end_slot"] = records[-1].slot
if "target_slots" in def_fields: kwargs["target_slots"] = [r.slot for r in records]
if "seed" in def_fields: kwargs["seed"] = 42
if "params" in def_fields: kwargs["params"] = {"shift_backward_slots": 5, "coverage": 0.25}

definition = ScenarioDefinition(**kwargs)
operations = scheduler.schedule(definition, records=records)
logger.info(f"Scheduled {len(operations)} operations")

# ------------------------------------------------------------------
# STEP 2: Apply overlay and check vote_slots
# ------------------------------------------------------------------
overlay_engine = L0OverlayEngine()

op = operations[0]
op_name = getattr(op, "operation_name", None)
logger.info(f"Operation: {op_name}")

target_slots = getattr(op, "target_slots", [])
target_validators = getattr(op, "target_validators", [])
params = getattr(op, "params", {})

logger.info(f"Target slots: {len(target_slots)}")
logger.info(f"Target validators: {len(target_validators)}")
logger.info(f"First 3 target validators: {target_validators[:3]}")

# Pick first target slot
first_target_slot = target_slots[0] if target_slots else records[0].slot
original_record = next((r for r in records if r.slot == first_target_slot), records[0])
logger.info(f"\nOriginal record slot {original_record.slot}:")
logger.info(f"  vote_txs count: {len(original_record.vote_txs)}")

# Find a target validator's vote in original
original_target_votes = [tx for tx in original_record.vote_txs if tx.voter_identity in target_validators]
logger.info(f"  Target validator votes in original: {len(original_target_votes)}")

if original_target_votes:
    tx = original_target_votes[0]
    logger.info(f"  Example target vote: voter={tx.voter_identity}, vote_slots={tx.vote_slots}")

# Apply overlay
op_cls = operation_registry.get(op_name)
if op_cls:
    protocol_op = op_cls(scenario_id="test", severity="moderate")

    record_idx = next((j for j, r in enumerate(records) if r.slot == first_target_slot), 0)
    prev_records = records[max(0, record_idx-2):record_idx]
    next_records = records[record_idx+1:record_idx+3]

    args = [original_record, protocol_op, target_validators, params, prev_records, next_records]
    args = args[:len(apply_params)]

    result = overlay_engine.apply(*args)
    mutated = getattr(result, "mutated", None)

    logger.info(f"\nMutated record slot {mutated.slot if mutated else 'N/A'}:")
    if mutated:
        logger.info(f"  vote_txs count: {len(mutated.vote_txs)}")
        mutated_target_votes = [tx for tx in mutated.vote_txs if tx.voter_identity in target_validators]
        logger.info(f"  Target validator votes in mutated: {len(mutated_target_votes)}")

        if mutated_target_votes:
            tx = mutated_target_votes[0]
            logger.info(f"  Example target vote: voter={tx.voter_identity}, vote_slots={tx.vote_slots}")

        # Compare ALL votes
        changes = 0
        for o_tx in original_record.vote_txs:
            m_tx = next((t for t in mutated.vote_txs if t.voter_identity == o_tx.voter_identity), None)
            if m_tx and o_tx.vote_slots != m_tx.vote_slots:
                changes += 1
                if changes <= 5:
                    logger.info(f"  CHANGED: {o_tx.voter_identity}: {o_tx.vote_slots} -> {m_tx.vote_slots}")

        logger.info(f"  Total vote_slots changes: {changes}")

        # Check non-target votes (should be unchanged)
        unchanged = 0
        for o_tx in original_record.vote_txs:
            if o_tx.voter_identity not in target_validators:
                m_tx = next((t for t in mutated.vote_txs if t.voter_identity == o_tx.voter_identity), None)
                if m_tx and o_tx.vote_slots == m_tx.vote_slots:
                    unchanged += 1
        logger.info(f"  Non-target votes unchanged: {unchanged}")

# ------------------------------------------------------------------
# STEP 3: Reconstruct and check
# ------------------------------------------------------------------
reconstructor = L0Reconstructor()
intents = [result.intent] if hasattr(result, "intent") and result.intent else []
mutated_records = reconstructor.reconstruct(records, intents)

reconstructed = next((r for r in mutated_records if r.slot == first_target_slot), None)
if reconstructed:
    logger.info(f"\nReconstructed record slot {reconstructed.slot}:")
    logger.info(f"  vote_txs count: {len(reconstructed.vote_txs)}")
    rec_target_votes = [tx for tx in reconstructed.vote_txs if tx.voter_identity in target_validators]
    logger.info(f"  Target validator votes in reconstructed: {len(rec_target_votes)}")

    if rec_target_votes:
        tx = rec_target_votes[0]
        logger.info(f"  Example target vote: voter={tx.voter_identity}, vote_slots={tx.vote_slots}")

    # Compare with original
    changes = 0
    for o_tx in original_record.vote_txs:
        r_tx = next((t for t in reconstructed.vote_txs if t.voter_identity == o_tx.voter_identity), None)
        if r_tx and o_tx.vote_slots != r_tx.vote_slots:
            changes += 1
    logger.info(f"  Total vote_slots changes in reconstructed: {changes}")

# ------------------------------------------------------------------
# STEP 4: Compute L1 and check delays
# ------------------------------------------------------------------
from src.l1.engine import L1Engine

l1_engine = L1Engine()
l1_engine.set_total_validators(len(stake_map))

# Compute baseline L1
baseline_l1 = l1_engine.compute_batch(records)
baseline_record = next((l1 for l1 in baseline_l1 if l1.slot == first_target_slot), None)

# Compute mutated L1
if hasattr(l1_engine, "reset"):
    l1_engine.reset()
l1_engine.set_total_validators(len(stake_map))
mutated_l1 = l1_engine.compute_batch(mutated_records)
mutated_l1_record = next((l1 for l1 in mutated_l1 if l1.slot == first_target_slot), None)

logger.info(f"\nL1 baseline slot {first_target_slot}:")
if baseline_record:
    logger.info(f"  vote_delay_variance: {baseline_record.vote_delay_variance}")
    logger.info(f"  vote_count: {baseline_record.vote_count}")

logger.info(f"\nL1 mutated slot {first_target_slot}:")
if mutated_l1_record:
    logger.info(f"  vote_delay_variance: {mutated_l1_record.vote_delay_variance}")
    logger.info(f"  vote_count: {mutated_l1_record.vote_count}")

# Manual delay computation from reconstructed L0
reconstructed_record = next((r for r in mutated_records if r.slot == first_target_slot), None)
if reconstructed_record:
    delays = []
    for tx in reconstructed_record.vote_txs:
        if tx.vote_slots:
            delay = reconstructed_record.slot - max(tx.vote_slots)
            delays.append(delay)

    logger.info(f"\nManual delays from reconstructed L0:")
    logger.info(f"  Total delays computed: {len(delays)}")
    if delays:
        unique_delays = sorted(set(delays))
        logger.info(f"  Unique delay values: {unique_delays}")
        delay_counts = {d: delays.count(d) for d in unique_delays}
        logger.info(f"  Delay counts: {delay_counts}")

        import statistics
        if len(delays) >= 2:
            mean = statistics.mean(delays)
            variance = sum((d - mean) ** 2 for d in delays) / len(delays)
            logger.info(f"  Manual variance: {variance:.4f}")
        else:
            logger.info(f"  Not enough delays for variance (need >=2, got {len(delays)})")

logger.info("\nDEBUG COMPLETE")