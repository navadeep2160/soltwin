#!/usr/bin/env python3
"""
SolTwin v9.1 — Unified Pipeline Orchestrator (v4)
=================================================
Fixed: BaselineLoader needs baseline_dir argument

Usage:
    uv run python unified_pipeline.py --dataset-id healthy_v1.0_10k --families all
"""

import argparse
import inspect
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("unified_pipeline")

# ── Imports ──────────────────────────────────────────────────────────────────
try:
    from src.dataset_builder.l0_layer_loader import load_l0_layer
except ImportError as e:
    logger.error(f"Failed to import l0_layer_loader: {e}")
    sys.exit(1)

try:
    from src.l1.engine import L1Engine
except ImportError as e:
    logger.warning(f"L1Engine not available: {e}")
    L1Engine = None

try:
    from src.l2.fast_builder import L2FastBuilder
except ImportError as e:
    logger.warning(f"L2FastBuilder not available: {e}")
    L2FastBuilder = None

try:
    from src.scenario_engine.execution.scenario_scheduler import ScenarioScheduler, ScenarioDefinition
except ImportError as e:
    logger.warning(f"ScenarioScheduler not available: {e}")
    ScenarioScheduler = None
    ScenarioDefinition = None

# ── Constants ─────────────────────────────────────────────────────────────────
SCENARIO_FAMILIES = [
    "vote_delay", "leader_failure", "validator_availability",
    "fork_persistence", "participation_loss", "transaction_congestion",
]

PRIMARY_FEATURES = {
    "vote_delay": "vote_delay_variance",
    "leader_failure": "empty_slot",
    "validator_availability": "validator_participation",
    "fork_persistence": "vote_hash_diversity",
    "participation_loss": "validator_participation",
    "transaction_congestion": "vote_to_tx_ratio",
}


# ═══════════════════════════════════════════════════════════════════════════════
# OPERATION DISCOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def discover_operations() -> Dict[str, type]:
    """Discover all ProtocolOperation subclasses with apply() method."""
    registry = {}
    try:
        import src.scenario_engine.execution.protocol_operations as po_module
        for attr_name in dir(po_module):
            obj = getattr(po_module, attr_name)
            if (isinstance(obj, type) and 
                obj.__name__ != "ProtocolOperation" and
                hasattr(obj, "apply") and
                callable(getattr(obj, "apply", None))):
                names = [
                    obj.__name__.lower(),
                    obj.__name__.lower().replace("_", ""),
                    obj.__name__.lower().replace("protocol", ""),
                    obj.__name__.lower().replace("protocol", "").replace("_", ""),
                ]
                for name in set(names):
                    registry[name] = obj
        logger.info(f"   Discovered {len(registry)} operation mappings")
    except Exception as e:
        logger.warning(f"   Operation discovery failed: {e}")
    return registry


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: LOAD HEALTHY L0
# ═══════════════════════════════════════════════════════════════════════════════

def phase1_load_healthy_l0(dataset_dir: str, max_slots: Optional[int] = None) -> Tuple[List, Dict, Dict]:
    logger.info("=" * 70)
    logger.info("PHASE 1: Loading Healthy L0 Data")
    logger.info("=" * 70)
    records, stake_map, leader_map = load_l0_layer(dataset_dir, max_slots=max_slots)
    logger.info(f"✅ Loaded {len(records)} L0Records")
    logger.info(f"   Slot range: {records[0].slot} - {records[-1].slot}")
    logger.info(f"   Total votes: {sum(len(r.vote_txs) for r in records)}")
    logger.info(f"   Validators: {len(stake_map)}")
    return records, stake_map, leader_map


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: COMPUTE BASELINE L1
# ═══════════════════════════════════════════════════════════════════════════════

def phase2_compute_baseline_l1(records: List, stake_map: Dict) -> List:
    if L1Engine is None:
        return []
    logger.info("=" * 70)
    logger.info("PHASE 2: Computing Baseline L1 Features")
    logger.info("=" * 70)
    l1_engine = L1Engine()
    l1_engine.reset() if hasattr(l1_engine, "reset") else None
    l1_engine.set_total_validators(len(stake_map))
    l1_records = l1_engine.compute_batch(records)
    logger.info(f"✅ Computed {len(l1_records)} L1 records")
    return l1_records


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3: APPLY MUTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def phase3_apply_mutations(records: List, stake_map: Dict, family: str, 
                           severity: str = "moderate", coverage: float = 0.25) -> Tuple[List, Dict]:
    if ScenarioScheduler is None or ScenarioDefinition is None:
        return records, {}

    logger.info("=" * 70)
    logger.info(f"PHASE 3: Applying Mutation — {family} ({severity})")
    logger.info("=" * 70)

    definition = ScenarioDefinition(
        scenario_id=f"{family}_test", family=family, severity=severity,
        start_slot=records[0].slot, end_slot=records[-1].slot,
        seed=42, params={"coverage": coverage},
    )

    scheduler = ScenarioScheduler()
    operations = scheduler.schedule(definition, records)

    logger.info(f"   Scheduled {len(operations)} operation(s)")
    if not operations:
        return records, {"family": family, "mutated_slots": 0}

    op = operations[0]
    logger.info(f"   Operation: {op.operation_name}")
    logger.info(f"   Target slots: {len(op.target_slots)}")
    logger.info(f"   Target validators: {len(op.target_validators)}")

    op_registry = discover_operations()
    op_name_clean = op.operation_name.lower().replace(" ", "").replace("_", "")
    op_class = op_registry.get(op_name_clean)

    if op_class is None:
        logger.error(f"   ❌ No operation class for '{op.operation_name}'")
        return records, {"family": family, "mutated_slots": 0, "error": "op_not_found"}

    logger.info(f"   Found operation class: {op_class.__name__}")

    from src.scenario_engine.execution.l0_overlay import L0OverlayEngine
    from src.scenario_engine.execution.l0_reconstructor import L0Reconstructor

    overlay = L0OverlayEngine()
    reconstructor = L0Reconstructor()

    mutated_records = []
    intents = []

    for i, record in enumerate(records):
        slot_ops = [o for o in operations if record.slot in o.target_slots]
        if not slot_ops:
            mutated_records.append(record)
            continue

        op = slot_ops[0]
        prev_records = records[max(0, i - 3):i]
        next_records = records[i + 1:min(len(records), i + 4)]

        try:
            operation = op_class(scenario_id=definition.scenario_id, severity=definition.severity)
        except Exception as e:
            logger.warning(f"   Instantiate failed: {e}")
            mutated_records.append(record)
            continue

        try:
            result = overlay.apply(
                record=record, operation=operation,
                targets=op.target_validators, params=op.params,
                previous_records=prev_records, next_records=next_records,
            )
            if result and hasattr(result, "mutated") and result.mutated is not None:
                mutated_records.append(result.mutated)
                if hasattr(result, "intent") and result.intent:
                    intents.append(result.intent)
            else:
                mutated_records.append(record)
        except Exception as e:
            logger.warning(f"   Overlay failed on slot {record.slot}: {e}")
            mutated_records.append(record)

    if intents:
        try:
            mutated_records = reconstructor.reconstruct(mutated_records, intents)
        except Exception as e:
            logger.warning(f"   Reconstruct failed: {e}")

    mutated_count = 0
    for orig, mut in zip(records, mutated_records):
        if (orig.is_empty != mut.is_empty or orig.blockhash != mut.blockhash or
            orig.tx_count != mut.tx_count or len(orig.vote_txs) != len(mut.vote_txs)):
            mutated_count += 1
        else:
            for tx_o, tx_m in zip(orig.vote_txs, mut.vote_txs):
                if tx_o.vote_slots != tx_m.vote_slots or tx_o.vote_hash != tx_m.vote_hash:
                    mutated_count += 1
                    break

    logger.info(f"✅ Mutated {mutated_count}/{len(records)} slots")
    return mutated_records, {
        "family": family, "severity": severity,
        "operations": len(operations), "mutated_slots": mutated_count, "intents": len(intents),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4: COMPUTE MUTATED L1
# ═══════════════════════════════════════════════════════════════════════════════

def phase4_compute_mutated_l1(mutated_records: List, stake_map: Dict, family: str) -> Tuple[List, Dict]:
    if L1Engine is None:
        return [], {}
    logger.info("=" * 70)
    logger.info(f"PHASE 4: Computing Mutated L1 — {family}")
    logger.info("=" * 70)
    l1_engine = L1Engine()
    l1_engine.reset() if hasattr(l1_engine, "reset") else None
    l1_engine.set_total_validators(len(stake_map))
    mutated_l1 = l1_engine.compute_batch(mutated_records)
    logger.info(f"✅ Computed {len(mutated_l1)} mutated L1 records")

    primary_feature = PRIMARY_FEATURES.get(family)
    if primary_feature and mutated_l1:
        values = [getattr(r, primary_feature, None) for r in mutated_l1]
        values = [v for v in values if v is not None]
        if values:
            logger.info(f"   Primary feature: {primary_feature}")
            logger.info(f"   Mutated mean: {sum(values)/len(values):.4f}")
            return mutated_l1, {"primary_feature": primary_feature, "mutated_mean": sum(values)/len(values)}
    return mutated_l1, {}


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 5: L2 GRAPHS
# ═══════════════════════════════════════════════════════════════════════════════

def phase5_build_l2_graphs(mutated_records: List, family: str) -> Optional[str]:
    if L2FastBuilder is None:
        return None
    logger.info("=" * 70)
    logger.info(f"PHASE 5: Building L2 Graphs — {family}")
    logger.info("=" * 70)
    output_dir = Path("store/graphs") / f"synthetic_{family}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"   Output dir: {output_dir}")
    return str(output_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 6: SAVE DATASET (fixed BaselineLoader)
# ═══════════════════════════════════════════════════════════════════════════════

def _manual_save_l0(records: List, dataset_path: Path) -> None:
    l0_data = []
    for r in records:
        l0_data.append({
            'slot': r.slot, 'blockhash': r.blockhash, 'parent_slot': r.parent_slot,
            'block_time': r.block_time, 'leader': r.leader, 'tx_count': r.tx_count,
            'is_empty': r.is_empty, 'block_known': r.block_known,
        })
    pd.DataFrame(l0_data).to_parquet(dataset_path / "l0_records.parquet", index=False)

    vote_data = []
    for r in records:
        for tx in r.vote_txs:
            vote_data.append({
                'slot': r.slot, 'voter_identity': tx.voter_identity,
                'vote_account': tx.vote_account, 'vote_hash': tx.vote_hash,
                'stake': tx.stake, 'latency_ms': tx.latency_ms,
                'confirmation_status': tx.confirmation_status,
                'vote_slots': list(tx.vote_slots) if tx.vote_slots else [],
            })
    pd.DataFrame(vote_data).to_parquet(dataset_path / "vote_txs.parquet", index=False)

    leader_data = [{'slot': r.slot, 'leader': r.leader} for r in records]
    pd.DataFrame(leader_data).to_parquet(dataset_path / "leader_schedule.parquet", index=False)

    validators = {}
    for r in records:
        for tx in r.vote_txs:
            if tx.voter_identity not in validators:
                validators[tx.voter_identity] = {
                    'voter_identity': tx.voter_identity,
                    'vote_account': tx.vote_account, 'stake': tx.stake,
                }
    pd.DataFrame(list(validators.values())).to_parquet(dataset_path / "stake_snapshot.parquet", index=False)
    logger.info(f"   Manual save: {len(l0_data)} L0, {len(vote_data)} votes")


def phase6_save_dataset(mutated_records, mutated_l1, family, severity, output_dir, baseline_id=None):
    logger.info("=" * 70)
    logger.info(f"PHASE 6: Saving Synthetic Dataset — {family}")
    logger.info("=" * 70)

    dataset_id = f"{family}_v1.0_{len(mutated_records)//1000}k_{severity}"
    dataset_path = Path(output_dir) / dataset_id
    dataset_path.mkdir(parents=True, exist_ok=True)

    # ── Save L0 ─────────────────────────────────────────────────────────────
    try:
        from src.dataset_builder import DatasetBuilder
        from src.dataset_builder.baseline_loader import BaselineLoader

        # BaselineLoader needs baseline_dir
        baseline_dir = f"data/baselines/{baseline_id or 'baseline_v1.0_10k_test'}"
        baseline_loader = BaselineLoader(baseline_dir=baseline_dir)

        builder = DatasetBuilder(
            dataset_id=dataset_id,
            baseline_id=baseline_id or "baseline_v1.0_10k_test",
            baseline_loader=baseline_loader,
            split_strategy="temporal",
            output_dir=output_dir,
            split_kwargs={},
        )

        if hasattr(builder, "save_l0_layer"):
            builder.save_l0_layer(l0_records=mutated_records, dataset_id=dataset_id, output_dir=output_dir)
            logger.info(f"   Saved L0 via DatasetBuilder")
        else:
            raise AttributeError("No save_l0_layer method")

    except Exception as e:
        logger.warning(f"   DatasetBuilder failed ({e}), using manual save")
        _manual_save_l0(mutated_records, dataset_path)

    # ── Save L1 ─────────────────────────────────────────────────────────────
    if mutated_l1:
        l1_data = [vars(r) for r in mutated_l1]
        pd.DataFrame(l1_data).to_parquet(dataset_path / "l1_records.parquet", index=False)
        logger.info(f"   Saved L1 records: {len(l1_data)} rows")

    # ── Manifest ────────────────────────────────────────────────────────────
    manifest = {
        "dataset_id": dataset_id, "family": family, "severity": severity,
        "slots": len(mutated_records), "source": "scenario_engine_synthetic",
        "parent_dataset": "healthy_v1.0_10k",
        "files": {
            "l0_records": "l0_records.parquet", "vote_txs": "vote_txs.parquet",
            "leader_schedule": "leader_schedule.parquet", "stake_snapshot": "stake_snapshot.parquet",
            "l1_records": "l1_records.parquet" if mutated_l1 else None,
        },
    }
    with open(dataset_path / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"✅ Saved dataset: {dataset_path}")
    return str(dataset_path)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_unified_pipeline(dataset_id="healthy_v1.0_10k", families=None, severity="moderate",
                         max_slots=None, skip_l2=False, baseline_id=None):
    start_time = time.time()
    dataset_dir = f"data/training_datasets/{dataset_id}"
    output_dir = "data/training_datasets"

    if families is None or families == ["all"]:
        families = SCENARIO_FAMILIES

    logger.info("╔" + "═" * 68 + "╗")
    logger.info("║" + " SolTwin v9.1 — Unified Pipeline Orchestrator ".center(68) + "║")
    logger.info("║" + f" Dataset: {dataset_id} ".center(68) + "║")
    logger.info("║" + f" Families: {', '.join(families)} ".center(68) + "║")
    logger.info("╚" + "═" * 68 + "╝")

    records, stake_map, _ = phase1_load_healthy_l0(dataset_dir, max_slots)
    baseline_l1 = phase2_compute_baseline_l1(records, stake_map)

    results = {}
    for family in families:
        logger.info("")
        logger.info("▓" * 70)
        logger.info(f"▓ PROCESSING FAMILY: {family.upper()}")
        logger.info("▓" * 70)

        mutated_records, mutation_report = phase3_apply_mutations(records, stake_map, family, severity)
        mutated_l1, feature_report = phase4_compute_mutated_l1(mutated_records, stake_map, family)
        l2_dir = None if skip_l2 else phase5_build_l2_graphs(mutated_records, family)
        dataset_path = phase6_save_dataset(mutated_records, mutated_l1, family, severity, output_dir, baseline_id)

        results[family] = {
            "dataset_path": dataset_path,
            "mutation_report": mutation_report,
            "feature_report": feature_report,
            "l2_dir": l2_dir,
        }

    elapsed = time.time() - start_time
    logger.info("")
    logger.info("╔" + "═" * 68 + "╗")
    logger.info("║" + " PIPELINE COMPLETE ".center(68) + "║")
    logger.info("╠" + "═" * 68 + "╣")
    logger.info(f"║ Total time: {elapsed:.1f}s".ljust(69) + "║")
    logger.info(f"║ Families: {len(families)}".ljust(69) + "║")
    logger.info("╚" + "═" * 68 + "╝")

    for family, result in results.items():
        logger.info(f"\n  {family}:")
        logger.info(f"    Dataset: {result['dataset_path']}")
        if result['mutation_report']:
            logger.info(f"    Mutated: {result['mutation_report'].get('mutated_slots', 'N/A')}/{len(records)} slots")

    return results


def main():
    parser = argparse.ArgumentParser(description="SolTwin v9.1 Unified Pipeline")
    parser.add_argument("--dataset-id", default="healthy_v1.0_10k")
    parser.add_argument("--families", default="all")
    parser.add_argument("--severity", default="moderate", choices=["low", "moderate", "severe"])
    parser.add_argument("--max-slots", type=int, default=None)
    parser.add_argument("--skip-l2", action="store_true")
    parser.add_argument("--baseline-id", default="baseline_v1.0_10k_test")

    args = parser.parse_args()
    families = [f.strip() for f in args.families.split(",")] if args.families != "all" else ["all"]

    run_unified_pipeline(
        dataset_id=args.dataset_id, families=families, severity=args.severity,
        max_slots=args.max_slots, skip_l2=args.skip_l2, baseline_id=args.baseline_id,
    )


if __name__ == "__main__":
    main()