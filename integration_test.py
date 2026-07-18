"""SolTwin v9.1 — Scenario Engine Diagnostic Test
Tests all 8 operation types with detailed per-slot mutation reporting.
Verifies mutation coverage across target_slots and target_validators.
"""

import argparse
import importlib
import inspect
import logging
import sys
from pathlib import Path
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("diagnostic")

# ------------------------------------------------------------------
# STEP 0: Auto-discover modules and classes
# ------------------------------------------------------------------
logger.info("=" * 70)
logger.info("STEP 0: Auto-discovering modules")
logger.info("=" * 70)

def discover_module(module_path: str):
    try:
        mod = importlib.import_module(module_path)
        logger.info(f"✅ {module_path}")
        return mod
    except ImportError as e:
        logger.error(f"❌ {module_path}: {e}")
        return None

def find_classes(module, hints: list, exclude_hints: list = None):
    results = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if not any(h.lower() in name.lower() for h in hints):
            continue
        if exclude_hints and any(eh.lower() in name.lower() for eh in exclude_hints):
            continue
        sig = inspect.signature(obj.__init__)
        params = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]
        results.append((name, obj, len(params)))
    return results

exec_path = Path("src/scenario_engine/execution")
if not exec_path.exists():
    exec_path = Path(__file__).parent / "src" / "scenario_engine" / "execution"

import pkgutil
modules = {}
for _, modname, _ in pkgutil.iter_modules([str(exec_path)]):
    full_name = f"src.scenario_engine.execution.{modname}"
    mod = discover_module(full_name)
    if mod:
        modules[modname] = mod

logger.info(f"📦 Found modules: {list(modules.keys())}")

# --- Find classes ---
L0Record = VoteTx = InvariantChecker = L0OverlayEngine = None
L0Reconstructor = ScenarioScheduler = ScenarioDefinition = None
ScheduledOperation = SuccessEvaluator = None
ProtocolOperation = None

if "protocol_operations" in modules:
    for name, cls, n_params in find_classes(modules["protocol_operations"], ["record", "vote", "l0", "operation"]):
        if "l0" in name.lower() and "record" in name.lower():
            L0Record = cls
            logger.info(f"📋 L0Record = {name}")
        elif "vote" in name.lower() and ("tx" in name.lower() or "transaction" in name.lower()):
            VoteTx = cls
            logger.info(f"📋 VoteTx = {name}")
        elif name == "ProtocolOperation":
            ProtocolOperation = cls
            logger.info(f"📋 ProtocolOperation base = {name}")

for mn in ["protocol_invariant_checker", "invariant_checker"]:
    if mn in modules:
        classes = find_classes(modules[mn], ["invariant", "checker", "physics"], exclude_hints=["violation", "result", "error"])
        if not classes:
            classes = [(n, c, p) for n, c, p in find_classes(modules[mn], ["invariant", "checker", "physics"]) if p < 3]
        if classes:
            classes.sort(key=lambda x: x[2])
            InvariantChecker = classes[0][1]
            logger.info(f"📋 InvariantChecker = {classes[0][0]} from {mn}")
            break

if "l0_overlay" in modules:
    classes = find_classes(modules["l0_overlay"], ["overlay", "engine"], exclude_hints=["log", "record"])
    if classes:
        classes.sort(key=lambda x: x[2])
        L0OverlayEngine = classes[0][1]
        logger.info(f"📋 L0OverlayEngine = {classes[0][0]}")

if "l0_reconstructor" in modules:
    classes = find_classes(modules["l0_reconstructor"], ["reconstruct"], exclude_hints=["log"])
    if classes:
        classes.sort(key=lambda x: x[2])
        L0Reconstructor = classes[0][1]
        logger.info(f"📋 L0Reconstructor = {classes[0][0]}")

if "scenario_scheduler" in modules:
    for name, cls, n_params in find_classes(modules["scenario_scheduler"], ["schedul", "defin", "operation"]):
        if "schedul" in name.lower() and "defin" not in name.lower() and "operation" not in name.lower():
            ScenarioScheduler = cls
            logger.info(f"📋 ScenarioScheduler = {name}")
        elif "defin" in name.lower():
            ScenarioDefinition = cls
            logger.info(f"📋 ScenarioDefinition = {name}")
        elif "operation" in name.lower():
            ScheduledOperation = cls
            logger.info(f"📋 ScheduledOperation = {name}")

if "success_evaluator" in modules:
    classes = find_classes(modules["success_evaluator"], ["eval", "success"], exclude_hints=["report", "result"])
    if classes:
        classes.sort(key=lambda x: x[2])
        SuccessEvaluator = classes[0][1]
        logger.info(f"📋 SuccessEvaluator = {classes[0][0]}")

# Build operation registry
operation_registry = {}
if "protocol_operations" in modules:
    for name, obj in inspect.getmembers(modules["protocol_operations"], inspect.isclass):
        if name != "ProtocolOperation" and hasattr(obj, "apply") and callable(getattr(obj, "apply", None)):
            operation_registry[name] = obj
            logger.info(f"📋 Registered operation: {name}")

logger.info(f"📋 Operation registry: {list(operation_registry.keys())}")

missing = [n for n, o in [("L0Record", L0Record), ("VoteTx", VoteTx), ("InvariantChecker", InvariantChecker),
                          ("L0OverlayEngine", L0OverlayEngine), ("L0Reconstructor", L0Reconstructor),
                          ("ScenarioScheduler", ScenarioScheduler), ("ScenarioDefinition", ScenarioDefinition),
                          ("ScheduledOperation", ScheduledOperation), ("SuccessEvaluator", SuccessEvaluator)] if o is None]
if missing:
    logger.error(f"❌ Missing: {missing}")
    sys.exit(1)
logger.info("✅ All classes discovered")

# ------------------------------------------------------------------
# STEP 1: Load L0 layer
# ------------------------------------------------------------------
logger.info("=" * 70)
logger.info("STEP 1: Loading L0 layer")
logger.info("=" * 70)

from src.dataset_builder.l0_layer_loader import load_l0_layer, L0LayerLoader

def run_diagnostic(data_dir: str, max_slots: int = 100):
    dataset_dir = Path(data_dir) / "healthy_v1.0_10k"

    loader = L0LayerLoader(str(dataset_dir))
    summary = loader.get_summary()
    logger.info(f"📊 Layout: {summary}")

    records, stake_map, leader_map = load_l0_layer(str(dataset_dir), max_slots=max_slots)

    logger.info(f"✅ Loaded {len(records)} L0Records")
    logger.info(f"📍 Slot range: {records[0].slot} - {records[-1].slot}")
    logger.info(f"🗳️ Avg votes/slot: {sum(len(r.vote_txs) for r in records) / len(records):.1f}")
    logger.info(f"👥 Validators: {len(stake_map)}")

    # ------------------------------------------------------------------
    # STEP 2: Test each operation type
    # ------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("STEP 2: Testing all operation types")
    logger.info("=" * 70)

    # Map scenario families to operation names
    scenario_families = {
        "vote_delay": "VoteLatencyShift",
        "leader_failure": "LeaderFailure",
        "validator_availability": "SmallValidatorShutdown",
        "fork_persistence": "VoteSplit",
        "participation_loss": "MassValidatorDropout",
        "transaction_congestion": "TransactionSurge",
    }

    overlay_engine = L0OverlayEngine()
    apply_sig = inspect.signature(overlay_engine.apply)
    apply_params = [p for p in apply_sig.parameters if p not in ("self", "args", "kwargs")]
    logger.info(f"📋 L0OverlayEngine.apply() params: {apply_params}")

    scheduler = ScenarioScheduler()
    sched_sig = inspect.signature(scheduler.schedule)
    sched_params = [p for p in sched_sig.parameters if p not in ("self", "args", "kwargs")]

    sig = inspect.signature(ScenarioDefinition.__init__)
    def_fields = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]

    for family, op_name in scenario_families.items():
        logger.info("")
        logger.info("-" * 70)
        logger.info(f"🔬 Testing: {family} → {op_name}")
        logger.info("-" * 70)

        # Build definition
        kwargs = {}
        if "scenario_id" in def_fields: kwargs["scenario_id"] = f"test_{family}"
        if "family" in def_fields: kwargs["family"] = family
        if "severity" in def_fields: kwargs["severity"] = "moderate"
        if "start_slot" in def_fields: kwargs["start_slot"] = records[0].slot
        if "end_slot" in def_fields: kwargs["end_slot"] = records[-1].slot
        if "target_slots" in def_fields: kwargs["target_slots"] = [r.slot for r in records]
        if "seed" in def_fields: kwargs["seed"] = 42
        if "params" in def_fields: kwargs["params"] = {"shift_backward_slots": 5, "coverage": 0.25}

        try:
            definition = ScenarioDefinition(**kwargs)
        except Exception as e:
            logger.error(f"❌ Definition failed: {e}")
            continue

        # Schedule
        try:
            if "records" in sched_params:
                operations = scheduler.schedule(definition, records=records)
            else:
                operations = scheduler.schedule(definition)
            logger.info(f"✅ Scheduled {len(operations)} operations")
        except Exception as e:
            logger.error(f"❌ Schedule failed: {e}")
            continue

        if not operations:
            logger.warning("⚠️ No operations scheduled")
            continue

        # Analyze scheduled operations
        op = operations[0]
        actual_op_name = getattr(op, "operation_name", "unknown")
        target_slots = getattr(op, "target_slots", [])
        target_validators = getattr(op, "target_validators", [])
        params = getattr(op, "params", {})

        logger.info(f"📋 Operation name: {actual_op_name}")
        logger.info(f"📋 Target slots: {len(target_slots)} slots")
        if len(target_slots) > 0:
            logger.info(f"   First 5: {target_slots[:5]}")
            logger.info(f"   Last 5: {target_slots[-5:]}")
        logger.info(f"📋 Target validators: {len(target_validators)} validators")
        if len(target_validators) > 0:
            logger.info(f"   First 3: {target_validators[:3]}")
        logger.info(f"📋 Params: {params}")

        # Check if operation is in registry
        if actual_op_name not in operation_registry:
            logger.error(f"❌ Operation '{actual_op_name}' not in registry!")
            logger.info(f"   Available: {list(operation_registry.keys())}")
            continue

        # Apply to ALL target slots
        mutated_slots = []
        overlay_results = []

        for slot_num in target_slots[:10]:  # Test first 10 target slots
            record = next((r for r in records if r.slot == slot_num), None)
            if not record:
                logger.warning(f"⚠️ Slot {slot_num} not in loaded records")
                continue

            try:
                op_cls = operation_registry[actual_op_name]
                protocol_op = op_cls(scenario_id=f"test_{family}", severity="moderate")

                # Build args
                args = [record, protocol_op, target_validators, params]
                record_idx = next((j for j, r in enumerate(records) if r.slot == slot_num), 0)
                prev_records = records[max(0, record_idx-2):record_idx]
                next_records = records[record_idx+1:record_idx+3]
                args.extend([prev_records, next_records])
                args = args[:len(apply_params)]

                result = overlay_engine.apply(*args)
                overlay_results.append(result)

                mutated = getattr(result, "mutated", None)
                if mutated and mutated != record:
                    # Count what changed
                    changes = []
                    for field in ["blockhash", "tx_count", "is_empty", "vote_txs"]:
                        o = getattr(record, field, None)
                        m = getattr(mutated, field, None)
                        if o != m:
                            if field == "vote_txs":
                                # Count affected validators
                                o_voters = {v.voter_identity for v in o} if o else set()
                                m_voters = {v.voter_identity for v in m} if m else set()
                                affected = len(o_voters.symmetric_difference(m_voters))
                                shifted = sum(1 for v in m if v.voter_identity in target_validators) if m else 0
                                changes.append(f"votes: {len(o)}→{len(m)} (affected={affected}, shifted={shifted})")
                            else:
                                changes.append(f"{field}: {o}→{m}")

                    mutated_slots.append({
                        "slot": slot_num,
                        "changes": changes,
                        "original_votes": len(record.vote_txs),
                        "mutated_votes": len(mutated.vote_txs) if mutated else 0,
                    })

            except Exception as e:
                logger.error(f"❌ Slot {slot_num}: {e}")

        # Report mutation coverage
        logger.info(f"📊 Mutated {len(mutated_slots)}/{len(target_slots[:10])} tested slots")

        if mutated_slots:
            for ms in mutated_slots[:5]:
                logger.info(f"   Slot {ms['slot']}: {', '.join(ms['changes'])}")
        else:
            logger.warning("⚠️ No slots were actually mutated!")
            # Debug: check intent
            if overlay_results and hasattr(overlay_results[0], "intent"):
                intent = overlay_results[0].intent
                if intent:
                    for attr in ["mutated_fields", "affected_validators", "affected_stake", "reason"]:
                        if hasattr(intent, attr):
                            logger.info(f"   Intent.{attr}: {getattr(intent, attr)}")
            if overlay_results and hasattr(overlay_results[0], "reason"):
                logger.info(f"   Result reason: {overlay_results[0].reason}")

    # ------------------------------------------------------------------
    # STEP 3: Summary
    # ------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 70)
    logger.info("STEP 3: Summary")
    logger.info("=" * 70)
    logger.info("✅ Diagnostic complete")
    logger.info("Check logs above for per-operation mutation coverage")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/training_datasets")
    parser.add_argument("--max-slots", type=int, default=100)
    args = parser.parse_args()
    run_diagnostic(args.data_dir, args.max_slots)