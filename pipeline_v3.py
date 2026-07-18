"""
pipeline_v3.py — SolTwin Scenario Engine Pipeline v3.0
=======================================================
Complete working pipeline with temporal templates, Hybrid+ stage assignment,
modular validation, and mentor-compliant reporting.

Architecture:
  Load YAML → Validate YAML → Resolve Severity → Resolve Temporal Template
  → Schedule → Execute → Apply Overlay → Recompute L1 → Impact Engine
  → Stage Engine → Quality → Export

Usage:
    cd ~/solana
    PYTHONPATH=~/solana/src uv run python pipeline_v3.py \
        --scenario vote_delay --severity moderate --dataset-id vd_v3.0_test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Logging
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("pipeline_v3")

# =============================================================================
# Imports (v3 components)
# =============================================================================

# Core models
from core.models import L0Record, L1Record, L2Record, RuleResult, Evidence

# L0 Loader
from dataset_builder.l0_layer_loader import load_l0_layer

# Existing pipeline components (v2.3, unchanged)
from l1.engine import L1Engine
from l1.delta import L1Delta
from l1.qa import L1QA
from l2.fast_builder import L2FastBuilder
from l2.slow_engine import L2SlowEngine
from detection.rule_based import RuleDetector
from detection.evidence_model import EvidenceModel
from dataset_builder.baseline_builder import BaselineBuilder
from dataset_builder.baseline_loader import BaselineLoader
from dataset_builder import DatasetBuilder

# v3 components
from scenario_engine.execution.scenario_scheduler_v3 import ScenarioSchedulerV3, TemporalSchedule
from scenario_engine.execution.protocol_operations_v3 import ProtocolOperation, create_operation, OperationContext
from scenario_engine.execution.impact_engine_v3 import ImpactEngineV3
from scenario_engine.execution.stage_engine_v3 import StageEngineV3
from scenario_engine.validation.validation_orchestrator_v3 import ValidationOrchestratorV3
from scenario_engine.validation.attack_verifier_v3 import AttackVerifierV3

# Scenario loading
from scenario_engine.library.scenario_loader import ScenarioLoader

# =============================================================================
# PHASE 1: Load & Validate Scenario Config
# =============================================================================

def load_scenario_config(
    scenario_id: str,
    severity: str,
    config_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load and resolve scenario YAML config for given severity."""
    logger.info(f"[V3] PHASE 1: Loading scenario '%s' / '%s'", scenario_id, severity)

    loader = ScenarioLoader(config_dir=config_dir)

    is_valid, errors = loader.validate(scenario_id)
    if not is_valid:
        raise ValueError(f"Scenario validation failed: {errors}")

    config = loader.resolve_for_severity(scenario_id, severity)
    severity_profile = config.get("severity_profiles", {}).get(severity, {})

    logger.info(f"[V3]   Family: {config.get('family', 'unknown')}")
    logger.info(f"[V3]   Template: {config.get('temporal_template', 'none')}")
    logger.info(f"[V3]   Operations: {len(config.get('protocol_operations', []))}")

    return config, severity_profile


# =============================================================================
# PHASE 2: Load Healthy L0 Records
# =============================================================================

def load_healthy_l0(
    dataset_dir: Path,
    max_slots: Optional[int] = None,
) -> Tuple[List[L0Record], Dict[str, int], Dict[int, str]]:
    """Load healthy L0 records from existing dataset."""
    logger.info(f"[V3] PHASE 2: Loading healthy L0 from {dataset_dir}")

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")

    records, stake, leaders = load_l0_layer(
        dataset_dir=str(dataset_dir),
        max_slots=max_slots,
    )

    logger.info(f"[V3]   Loaded {len(records)} L0 records, {len(stake)} validators")
    if records:
        logger.info(f"[V3]   Slot range: {records[0].slot} - {records[-1].slot}")

    return records, stake, leaders


# =============================================================================
# PHASE 3: Resolve Temporal Template
# =============================================================================

def resolve_temporal_template(
    config: Dict[str, Any],
    config_dir: Path,
) -> Dict[str, Any]:
    """Resolve temporal template from severity_profiles.yaml."""
    logger.info("[V3] PHASE 3: Resolving temporal template")

    template_name = config.get("temporal_template", "phased")

    # Load severity_profiles.yaml
    profiles_path = config_dir / "severity_profiles.yaml"
    if not profiles_path.exists():
        logger.warning(f"[V3]   severity_profiles.yaml not found, using default phased template")
        return _default_phased_template()

    import yaml
    with open(profiles_path) as f:
        profiles = yaml.safe_load(f)

    templates = profiles.get("temporal_templates", {})
    template = templates.get(template_name, {})

    if not template:
        logger.warning(f"[V3]   Template '{template_name}' not found, using default")
        return _default_phased_template()

    logger.info(f"[V3]   Template: '{template_name}' with {len(template.get('phases', []))} phases")
    return template


def _default_phased_template() -> Dict[str, Any]:
    """Default phased template if YAML not found."""
    return {
        "name": "phased",
        "phases": [
            {"name": "warmup", "duration_pct": 10, "severity_multiplier": 0.0, "stage": "S0"},
            {"name": "injection", "duration_pct": 10, "severity_multiplier": 0.3, "stage": "S1"},
            {"name": "growth", "duration_pct": 20, "severity_multiplier": 0.7, "stage": "S2"},
            {"name": "peak", "duration_pct": 20, "severity_multiplier": 1.0, "stage": "S3"},
            {"name": "recovery", "duration_pct": 25, "severity_multiplier": 0.4, "stage": "S2"},
            {"name": "cooldown", "duration_pct": 15, "severity_multiplier": 0.1, "stage": "S0"},
        ],
    }


# =============================================================================
# PHASE 4: Schedule Operations
# =============================================================================

def schedule_operations_v3(
    config: Dict[str, Any],
    severity_profile: Dict[str, Any],
    temporal_template: Dict[str, Any],
    records: List[L0Record],
    seed: int = 42,
) -> TemporalSchedule:
    """Build temporal schedule using v3 scheduler."""
    logger.info("[V3] PHASE 4: Scheduling operations (v3)")

    scenario_id = config.get("scenario_id", "unknown")
    severity = config.get("_resolved_severity", "moderate")
    severity_params = severity_profile.get("params", {})

    scheduler = ScenarioSchedulerV3(seed=seed)
    schedule = scheduler.schedule(
        scenario_id=scenario_id,
        severity=severity,
        temporal_template=temporal_template,
        severity_params=severity_params,
        records=records,
    )

    logger.info(f"[V3]   Phases: {len(schedule.phases)}")
    logger.info(f"[V3]   Attack slots: {schedule.attack_slots}")
    logger.info(f"[V3]   Recovery slots: {schedule.recovery_slots}")
    logger.info(f"[V3]   Baseline slots: {schedule.baseline_slots}")

    return schedule


# =============================================================================
# PHASE 5: Apply Mutations
# =============================================================================

def apply_mutations_v3(
    records: List[L0Record],
    schedule: TemporalSchedule,
) -> Tuple[List[L0Record], List[Any], Dict[str, Any]]:
    """Apply scheduled operations using v3 protocol operations directly."""
    logger.info("[V3] PHASE 5: Applying mutations (v3 direct)")

    slot_to_record: Dict[int, L0Record] = {r.slot: r for r in records}
    slot_to_index: Dict[int, int] = {r.slot: i for i, r in enumerate(records)}
    intents = []
    success_count = 0
    failed_count = 0

    for op in schedule.operations:
        operation = op.create_operation()

        for slot in op.target_slots:
            if slot not in slot_to_record:
                continue

            record = slot_to_record[slot]
            idx = slot_to_index[slot]

            prev_records = records[max(0, idx - 5):idx]
            next_records = records[idx + 1:min(len(records), idx + 6)]

            # Build v3 context with phase info
            phase_intent = op.phase_intent
            context = OperationContext(
                current_record=record,
                previous_records=prev_records,
                next_records=next_records,
                slot_index=idx,
                phase_name=phase_intent.phase_name,
                severity_multiplier=phase_intent.severity_multiplier,
            )

            try:
                mutated, intent = operation.apply(context, op.target_validators, op.params)
                if mutated and mutated != record:
                    slot_to_record[slot] = mutated
                    intents.append(intent)
                    success_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                logger.warning(f"Mutation failed on slot {slot}: {e}")
                failed_count += 1

    mutated_records = [slot_to_record[r.slot] for r in records]
    stats = {
        "success_count": success_count,
        "failed_count": failed_count,
        "total_attempts": success_count + failed_count,
        "success_rate": success_count / max(1, success_count + failed_count),
    }

    logger.info(f"[V3]   Mutations: {success_count} success, {failed_count} failed")

    return mutated_records, intents, stats


# =============================================================================
# PHASE 6: Reconstruct L0
# =============================================================================

def reconstruct_l0(
    original_records: List[L0Record],
    mutated_records: List[L0Record],
    intents: List[Any],
) -> Tuple[List[L0Record], Dict[str, Any]]:
    """Reconstruct and verify mutated L0 records."""
    logger.info("[V3] PHASE 6: Reconstructing L0")

    from scenario_engine.execution.l0_reconstructor import L0Reconstructor

    reconstructor = L0Reconstructor()
    reconstructed = reconstructor.reconstruct(original_records, intents)

    is_deterministic, diffs = reconstructor.verify_determinism(
        original_records=original_records,
        expected_mutated=mutated_records,
        intents=intents,
    )

    if not is_deterministic:
        logger.warning(f"[V3]   Determinism: {len(diffs)} differences")
    else:
        logger.info("[V3]   Determinism: PASSED")

    stats = reconstructor.get_stats()
    return reconstructed, stats


# =============================================================================
# PHASE 7: Run Detection Pipeline (L1 -> L2 -> Detection)
# =============================================================================

def run_detection_pipeline(
    l0_records: List[L0Record],
    stake_map: Dict[str, int],
    baseline_dir: Optional[Path] = None,
) -> Tuple[List[L1Record], List[L2Record], List[RuleResult], List[Evidence], Dict[str, Any]]:
    """Run L1->L2->Detection on L0 records."""
    logger.info("[V3] PHASE 7: Running L1->L2->Detection")

    l1_engine = L1Engine()
    l1_delta = L1Delta()
    l1_qa = L1QA()
    l2_builder = L2FastBuilder()
    l2_slow = L2SlowEngine()
    detector = RuleDetector()
    evidence_model = EvidenceModel()

    # Load healthy baselines
    if baseline_dir and baseline_dir.exists():
        loaded = 0
        for bf in baseline_dir.glob("*.json"):
            if bf.name in ("metadata.json", "quality.json", "summary.csv"):
                continue
            try:
                with open(bf) as f:
                    full_baseline = json.load(f)
                if "statistics" in full_baseline:
                    stats = full_baseline["statistics"]
                    stats["sample_count"] = full_baseline.get("total_samples", 0)
                    feature_name = full_baseline.get("feature_name", bf.stem)
                    l1_delta.load_baseline(feature_name, stats)
                    loaded += 1
            except Exception as e:
                logger.warning(f"[V3]   Failed to load baseline {bf.name}: {e}")
        logger.info(f"[V3]   Loaded {loaded} healthy baselines")

    l1_engine.set_total_validators(len(stake_map))
    l2_builder.init_validators(stake_map)

    l1_records: List[L1Record] = []
    l2_records: List[L2Record] = []
    rule_results: List[RuleResult] = []
    evidence_list: List[Evidence] = []

    timings = {"l1_compute": 0.0, "delta": 0.0, "l2": 0.0, "detection": 0.0}
    qa_passed = qa_failed = 0

    chunk_size = 50
    for chunk_start in range(0, len(l0_records), chunk_size):
        chunk = l0_records[chunk_start:chunk_start + chunk_size]

        t0 = time.perf_counter()
        l1_batch = l1_engine.compute_batch(chunk)
        timings["l1_compute"] += time.perf_counter() - t0

        for l0, l1 in zip(chunk, l1_batch):
            l1_records.append(l1)

            t0 = time.perf_counter()
            deltas = l1_delta.compute(l1)
            timings["delta"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            l2 = l2_builder.compute(l1)
            l2 = l2_slow.enrich(l2)
            timings["l2"] += time.perf_counter() - t0
            l2_records.append(l2)

            t0 = time.perf_counter()
            result = detector.detect(l1, l2, deltas)
            evidence = evidence_model.from_rule_result(result, l1, l2)
            timings["detection"] += time.perf_counter() - t0

            rule_results.append(result)
            if evidence:
                evidence_list.append(evidence)

            is_valid, _ = l1_qa.validate(l1)
            if is_valid:
                qa_passed += 1
            else:
                qa_failed += 1

    logger.info(f"[V3]   L1: {len(l1_records)}, L2: {len(l2_records)}")
    logger.info(f"[V3]   QA: {qa_passed} passed, {qa_failed} failed")

    return l1_records, l2_records, rule_results, evidence_list, timings


# =============================================================================
# PHASE 8: Impact Engine
# =============================================================================

def run_impact_engine(
    schedule: TemporalSchedule,
    l1_records: List[L1Record],
    config: Dict[str, Any],
) -> List[Any]:
    """Run impact engine on mutated L1 records."""
    logger.info("[V3] PHASE 8: Running Impact Engine")

    impact_engine = ImpactEngineV3()
    impact_reports = []

    scenario_id = config.get("scenario_id", "unknown")
    severity = config.get("_resolved_severity", "moderate")
    severity_params = config.get("severity_profiles", {}).get(severity, {}).get("params", {})

    for l1 in l1_records:
        phase = schedule.get_phase_for_slot(l1.slot)
        phase_name = phase.name if phase else "unknown"
        mult = phase.severity_multiplier if phase else 1.0

        report = impact_engine.compute_impact_report(
            scenario_id=scenario_id,
            severity=severity,
            phase_name=phase_name,
            params=severity_params,
            severity_multiplier=mult,
            l1_record=l1,
        )
        impact_reports.append(report)

    logger.info(f"[V3]   Generated {len(impact_reports)} impact reports")
    return impact_reports


# =============================================================================
# PHASE 9: Stage Engine (Hybrid+)
# =============================================================================

def run_stage_engine(
    schedule: TemporalSchedule,
    l1_records: List[L1Record],
    impact_reports: List[Any],
) -> List[Any]:
    """Run Hybrid+ stage assignment."""
    logger.info("[V3] PHASE 9: Running Stage Engine (Hybrid+)")

    stage_engine = StageEngineV3()
    assignments = stage_engine.assign_stages_batch(
        schedule=schedule,
        l1_records=l1_records,
        impact_reports=impact_reports,
    )

    # Log stage distribution
    stages = {}
    for a in assignments:
        s = a.final_stage
        stages[s] = stages.get(s, 0) + 1

    logger.info(f"[V3]   Stage distribution: {stages}")
    return assignments


# =============================================================================
# PHASE 10: Validation
# =============================================================================

def run_validation(
    config: Dict[str, Any],
    schedule: TemporalSchedule,
    l0_changes: Dict[str, Any],
    original_l1: List[L1Record],
    mutated_l1: List[L1Record],
    stage_assignments: List[Any],
    l0_records: List[L0Record],
    l1_records: List[L1Record],
    dataset_paths: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full validation orchestrator."""
    logger.info("[V3] PHASE 10: Running Validation Orchestrator")

    orchestrator = ValidationOrchestratorV3()
    result = orchestrator.validate_full(
        config=config,
        schedule=schedule,
        l0_changes=l0_changes,
        original_l1=original_l1,
        mutated_l1=mutated_l1,
        stage_assignments=stage_assignments,
        l0_records=l0_records,
        l1_records=l1_records,
        dataset_paths=dataset_paths,
        manifest=manifest,
    )

    logger.info(f"[V3]   Quality: {result['quality_score']:.3f}")
    logger.info(f"[V3]   Confidence: {result['confidence']:.3f}")
    logger.info(f"[V3]   Recommendation: {result['recommendation']}")

    return result


# =============================================================================
# PHASE 11: Attack Verification
# =============================================================================

def run_attack_verification(
    schedule: TemporalSchedule,
    config: Dict[str, Any],
    original_l1: List[L1Record],
    mutated_l1: List[L1Record],
    stage_assignments: List[Any],
) -> Dict[str, Any]:
    """Run attack execution verification."""
    logger.info("[V3] PHASE 11: Running Attack Verifier")

    verifier = AttackVerifierV3()
    report = verifier.verify(
        schedule=schedule,
        config=config,
        original_l1=original_l1,
        mutated_l1=mutated_l1,
        stage_assignments=stage_assignments,
    )

    logger.info(f"[V3]   Duration: {'PASS' if report.duration_verified else 'FAIL'}")
    logger.info(f"[V3]   Magnitude: {'PASS' if report.magnitude_verified else 'FAIL'}")
    logger.info(f"[V3]   Recovery: {'PASS' if report.recovery_verified else 'FAIL'}")

    return report.to_dict()


# =============================================================================
# PHASE 12-14: Build Baseline, Dataset, Export
# =============================================================================

def build_baseline(
    l1_records: List[L1Record],
    baseline_id: str,
    output_dir: Path,
) -> List[Path]:
    """Build baseline from mutated L1 records."""
    logger.info("[V3] PHASE 12: Building baseline")

    baseline_builder = BaselineBuilder(
        output_dir=str(output_dir),
        config_path="config/baseline_builder.yaml",
    )
    baseline_builder.add_records(l1_records)

    first_slot = l1_records[0].slot if l1_records else 0
    last_slot = l1_records[-1].slot if l1_records else 0

    baseline_paths = baseline_builder.build_all(
        baseline_id=baseline_id,
        reference_dataset=f"soltwin_v3_{len(l1_records)}_slots_{first_slot}_{last_slot}",
        epoch_range=(0, 0),
    )

    logger.info(f"[V3]   Built {len(baseline_paths)} baseline files")
    return baseline_paths


def build_dataset(
    l0_records: List[L0Record],
    l1_records: List[L1Record],
    stage_assignments: List[Any],
    baseline_id: str,
    dataset_id: str,
    output_dir: Path,
) -> Dict[str, Path]:
    """Build training dataset with v3 stage assignments."""
    logger.info("[V3] PHASE 13: Building dataset")

    dataset_builder = DatasetBuilder(
        dataset_id=dataset_id,
        baseline_id=baseline_id,
        baseline_loader=BaselineLoader(str(output_dir.parent / "baselines")),
        split_strategy="temporal",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        output_dir=str(output_dir),
    )

    dataset_builder.set_versions(
        feature_registry_version="features_v3.0",
        rule_registry_version="rules_v3.0",
        l1_engine_version="l1_v3.0",
        l2_builder_version="l2_v3.0",
        git_commit="scenario_engine_v3.0",
    )

    # Use v3 stage assignments instead of detector results
    for l1, assignment in zip(l1_records, stage_assignments):
        stage = assignment.final_stage if hasattr(assignment, "final_stage") else "S0"
        dataset_builder.add_record(
            l1_record=l1,
            stage=stage,
            triggered_rules=[],
            graph_snapshot_id=None,
        )

    paths = dataset_builder.build()

    dataset_builder.save_l0_layer(
        l0_records=l0_records,
        dataset_id=dataset_id,
        output_dir=str(output_dir),
    )

    logger.info(f"[V3]   Dataset: {dataset_id}")
    return paths


def export_dataset(
    dataset_id: str,
    output_dir: Path,
    config: Dict[str, Any],
    schedule: TemporalSchedule,
    validation_result: Dict[str, Any],
    attack_report: Dict[str, Any],
    stage_assignments: List[Any],
) -> Path:
    """Export dataset with v3 manifest."""
    logger.info("[V3] PHASE 14: Exporting with v3 manifest")

    # Build v3 manifest
    stages = {}
    for a in stage_assignments:
        s = a.final_stage if hasattr(a, "final_stage") else "S0"
        stages[s] = stages.get(s, 0) + 1

    manifest = {
        "dataset_id": dataset_id,
        "scenario_id": config.get("scenario_id", "unknown"),
        "severity": config.get("_resolved_severity", "moderate"),
        "family": config.get("family", "unknown"),
        "temporal_template": config.get("temporal_template", "unknown"),
        "engine_version": "v3.0.0",
        "total_slots": len(stage_assignments),
        "stage_distribution": stages,
        "attack": {
            "start_slot": attack_report.get("duration", {}).get("attack_start_slot", -1),
            "end_slot": attack_report.get("duration", {}).get("attack_end_slot", -1),
            "duration_slots": attack_report.get("duration", {}).get("attack_duration_slots", 0),
            "recovery_slots": attack_report.get("duration", {}).get("recovery_duration_slots", 0),
        },
        "validation": validation_result,
        "attack_verification": attack_report,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    manifest_path = output_dir / dataset_id / "manifest_v3.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"[V3]   Manifest: {manifest_path}")
    return manifest_path


# =============================================================================
# COMPARE L0 (for mutation verification)
# =============================================================================

def compare_l0_records(
    original: List[L0Record],
    mutated: List[L0Record],
) -> Dict[str, Any]:
    """Compare original vs mutated L0 records."""
    changes = {
        "total_slots": len(original),
        "mutated_slots": 0,
        "unchanged_slots": 0,
        "sample_changes": [],
    }

    for orig, mut in zip(original, mutated):
        slot_changed = False
        slot_changes = {}

        for field in ["blockhash", "tx_count", "is_empty", "block_known"]:
            orig_val = getattr(orig, field)
            mut_val = getattr(mut, field)
            if orig_val != mut_val:
                slot_changed = True
                slot_changes[field] = {"from": orig_val, "to": mut_val}

        if len(orig.vote_txs) != len(mut.vote_txs):
            slot_changed = True
            slot_changes["vote_txs_count"] = {"from": len(orig.vote_txs), "to": len(mut.vote_txs)}

        if slot_changed:
            changes["mutated_slots"] += 1
            if len(changes["sample_changes"]) < 3:
                changes["sample_changes"].append({"slot": orig.slot, "changes": slot_changes})
        else:
            changes["unchanged_slots"] += 1

    return changes


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline_v3(
    scenario: str,
    severity: str,
    dataset_id: str,
    healthy_dataset: Path = Path("data/training_datasets/healthy_v2.0_10k"),
    output_dir: Path = Path("data/training_datasets"),
    config_dir: Path = Path("src/scenario_engine/scenarios"),
    baseline_dir: Path = Path("data/baselines/baseline_v1.0_10k_test"),
    seed: int = 42,
    max_slots: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run complete v3 scenario engine pipeline."""
    t_start = time.perf_counter()

    logger.info("=" * 70)
    logger.info("SOLTWIN SCENARIO ENGINE PIPELINE v3.0")
    logger.info("=" * 70)
    logger.info(f"[V3] Scenario: {scenario} | Severity: {severity} | Dataset: {dataset_id}")

    # PHASE 1: Load config
    config, severity_profile = load_scenario_config(scenario, severity, config_dir)
    
    # FIX: ScenarioLoader drops temporal_template, read from raw YAML
    if not config.get("temporal_template"):
        import yaml
        raw_path = config_dir / f"{scenario}.yaml"
        if raw_path.exists():
            with open(raw_path) as f:
                raw = yaml.safe_load(f)
            config["temporal_template"] = raw.get("temporal_template", "phased")
            logger.info(f"[V3]   Template (from raw YAML): {config['temporal_template']}")

    # PHASE 2: Load healthy L0
    l0_records, stake_map, leaders = load_healthy_l0(healthy_dataset, max_slots)

    if dry_run:
        logger.info("*** DRY RUN — stopping before mutations ***")
        return {"scenario": scenario, "severity": severity, "dataset_id": dataset_id, "dry_run": True}

    # PHASE 3: Resolve temporal template
    temporal_template = resolve_temporal_template(config, config_dir)

    # PHASE 4: Schedule
    schedule = schedule_operations_v3(config, severity_profile, temporal_template, l0_records, seed)

    # PHASE 5: Apply mutations
    mutated_l0, intents, overlay_stats = apply_mutations_v3(l0_records, schedule)

    # PHASE 5.5: Verify mutations
    l0_changes = compare_l0_records(l0_records, mutated_l0)
    logger.info(f"[V3]   L0 mutation: {l0_changes['mutated_slots']}/{l0_changes['total_slots']} slots changed")

    # PHASE 6: Reconstruct
    reconstructed, recon_stats = reconstruct_l0(l0_records, mutated_l0, intents)
    final_l0 = reconstructed

    # PHASE 7: Detection on mutated
    mut_l1, mut_l2, mut_rules, mut_evidence, mut_timing = run_detection_pipeline(
        final_l0, stake_map, baseline_dir
    )

    # PHASE 7b: Detection on original (for comparison)
    orig_l1, _, _, _, _ = run_detection_pipeline(l0_records, stake_map, baseline_dir)

    # PHASE 8: Impact Engine
    impact_reports = run_impact_engine(schedule, mut_l1, config)

    # PHASE 9: Stage Engine
    stage_assignments = run_stage_engine(schedule, mut_l1, impact_reports)

    # PHASE 10: Validation
    dataset_paths = {}  # Will be populated after dataset build
    manifest = {}
    validation_result = run_validation(
        config, schedule, l0_changes, orig_l1, mut_l1,
        stage_assignments, l0_records, mut_l1, dataset_paths, manifest
    )

    # PHASE 11: Attack Verification
    attack_report = run_attack_verification(schedule, config, orig_l1, mut_l1, stage_assignments)

    # PHASE 12: Baseline
    baseline_id = f"{dataset_id}_baseline"
    baseline_paths = build_baseline(mut_l1, baseline_id, output_dir.parent / "baselines")

    # PHASE 13: Dataset
    dataset_paths = build_dataset(final_l0, mut_l1, stage_assignments, baseline_id, dataset_id, output_dir)

    # PHASE 14: Export
    manifest_path = export_dataset(dataset_id, output_dir, config, schedule, validation_result, attack_report, stage_assignments)

    # Summary
    t_total = time.perf_counter() - t_start
    stages = {}
    for a in stage_assignments:
        s = a.final_stage if hasattr(a, "final_stage") else "S0"
        stages[s] = stages.get(s, 0) + 1

    logger.info("" + "=" * 70)
    logger.info("PIPELINE v3.0 COMPLETE")
    logger.info("=" * 70)
    logger.info(f"[V3] Time: {t_total:.2f}s")
    logger.info(f"[V3] L0: {len(l0_records)} | Mutations: {overlay_stats['success_count']}")
    logger.info(f"[V3] L1: {len(mut_l1)} | Stages (v3): {stages}")
    logger.info(f"[V3] Quality: {validation_result['quality_score']:.3f} | Confidence: {validation_result['confidence']:.3f}")
    logger.info(f"[V3] Attack: duration={attack_report.get('duration', {}).get('attack_duration_slots', 0)} slots")
    logger.info(f"[V3] Recommendation: {validation_result['recommendation']}")
    logger.info(f"[V3] Output: {output_dir / dataset_id}")

    return {
        "scenario": scenario,
        "severity": severity,
        "dataset_id": dataset_id,
        "passed": validation_result["recommendation"] == "EXPORT",
        "quality_score": validation_result["quality_score"],
        "confidence": validation_result["confidence"],
        "recommendation": validation_result["recommendation"],
        "total_time_s": t_total,
        "l0_records": len(l0_records),
        "mutations": overlay_stats,
        "l1_records": len(mut_l1),
        "stages": stages,
        "attack_report": attack_report,
        "validation": validation_result,
        "dataset_paths": {k: str(v) for k, v in dataset_paths.items()},
        "manifest": str(manifest_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="SolTwin Scenario Engine Pipeline v3.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run python pipeline_v3.py --scenario vote_delay --severity moderate --dataset-id vd_v3_test
  uv run python pipeline_v3.py --scenario leader_failure --severity severe --dataset-id lf_v3_test
  uv run python pipeline_v3.py --scenario vote_delay --severity mild --max-slots 1000 --dry-run
        """,
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--severity", required=True, choices=["mild", "moderate", "severe"])
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--healthy-dataset", default="data/training_datasets/healthy_v2.0_10k")
    parser.add_argument("--output-dir", default="data/training_datasets")
    parser.add_argument("--config-dir", default="src/scenario_engine/scenarios")
    parser.add_argument("--baseline-dir", default="data/baselines/baseline_v1.0_10k_test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-slots", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    result = run_pipeline_v3(
        scenario=args.scenario,
        severity=args.severity,
        dataset_id=args.dataset_id,
        healthy_dataset=Path(args.healthy_dataset),
        output_dir=Path(args.output_dir),
        config_dir=Path(args.config_dir),
        baseline_dir=Path(args.baseline_dir),
        seed=args.seed,
        max_slots=args.max_slots,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(" " + json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()