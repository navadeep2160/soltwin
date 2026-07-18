#!/usr/bin/env python3
"""
Quick validation test for scenario_engine_pipeline.py
Run this before the full pipeline to catch import/path issues.
"""

import sys
from pathlib import Path

def test_imports():
    """Test that all imports resolve."""
    print("Testing imports...")

    try:
        from scenario_engine.execution.protocol_operations import (
            ProtocolOperation, OperationContext, OperationIntent,
            create_operation, OPERATION_REGISTRY,
        )
        print("  Execution layer: OK")
    except Exception as e:
        print(f"  Execution layer: FAIL - {e}")
        return False

    try:
        from scenario_engine.execution.l0_overlay import L0OverlayEngine, OverlayResult
        from scenario_engine.execution.l0_reconstructor import L0Reconstructor
        from scenario_engine.execution.scenario_scheduler import (
            ScenarioScheduler, ScenarioDefinition, ScheduledOperation,
        )
        from scenario_engine.execution.success_evaluator import (
            SuccessEvaluator, ScenarioMetadata,
        )
        print("  Execution components: OK")
    except Exception as e:
        print(f"  Execution components: FAIL - {e}")
        return False

    try:
        from scenario_engine.library.scenario_loader import ScenarioLoader
        print("  Library loader: OK")
    except Exception as e:
        print(f"  Library loader: FAIL - {e}")
        return False

    try:
        from core.models import L0Record, L1Record, L2Record, RuleResult, Evidence
        print("  Core models: OK")
    except Exception as e:
        print(f"  Core models: FAIL - {e}")
        return False

    try:
        from dataset_builder.l0_layer_loader import L0LayerLoader, load_l0_layer
        print("  L0 loader: OK")
    except Exception as e:
        print(f"  L0 loader: FAIL - {e}")
        return False

    try:
        from l1.engine import L1Engine
        from l1.delta import L1Delta
        from l1.qa import L1QA
        from l2.fast_builder import L2FastBuilder
        from l2.slow_engine import L2SlowEngine
        from detection.rule_based import RuleDetector
        from detection.evidence_model import EvidenceModel
        from feature_store.registry import FeatureRegistry
        from dataset_builder.baseline_builder import BaselineBuilder
        from dataset_builder.baseline_loader import BaselineLoader
        from dataset_builder import DatasetBuilder, DatasetLoader
        print("  Existing pipeline: OK")
    except Exception as e:
        print(f"  Existing pipeline: FAIL - {e}")
        return False

    try:
        from scenario_engine.export.scenario_exporter import ScenarioExporter, ExportConfig
        from scenario_engine.export.manifest_builder import ManifestBuilder, DatasetType
        print("  Export layer: OK")
    except Exception as e:
        print(f"  Export layer: FAIL - {e}")
        return False

    return True


def test_scenario_loader(config_dir: Path):
    """Test that scenario loader works with your YAMLs."""
    print("\nTesting scenario loader...")

    from scenario_engine.library.scenario_loader import ScenarioLoader

    loader = ScenarioLoader(config_dir=str(config_dir))

    scenarios = ["leader_failure", "vote_delay", "fork_persistence",
                 "participation_loss", "transaction_congestion", "validator_availability"]

    all_pass = True
    for s in scenarios:
        is_valid, errors = loader.validate(s)
        status = "PASS" if is_valid else "FAIL"
        print(f"  {s:30s} {status}")
        if not is_valid:
            print(f"    Errors: {errors}")
            all_pass = False

    return all_pass


def test_registry():
    """Test operation registry."""
    print("\nTesting operation registry...")

    from scenario_engine.execution.protocol_operations import OPERATION_REGISTRY

    expected = [
        "VoteLatencyShift", "LeaderFailure", "ValidatorDropout",
        "SmallValidatorShutdown", "MassValidatorDropout",
        "VoteSplit", "TransactionSurge", "VoteLatencyIncrease",
    ]

    all_pass = True
    for op in expected:
        if op in OPERATION_REGISTRY:
            print(f"  {op:30s} REGISTERED")
        else:
            print(f"  {op:30s} MISSING")
            all_pass = False

    return all_pass


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", default="src/scenario_engine/scenarios")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)

    print("=" * 60)
    print("SCENARIO ENGINE PIPELINE VALIDATION")
    print("=" * 60)

    ok = True
    ok &= test_imports()
    ok &= test_registry()

    if config_dir.exists():
        ok &= test_scenario_loader(config_dir)
    else:
        print(f"\nConfig dir not found: {config_dir}")
        print("Skipping scenario loader test")

    print("\n" + "=" * 60)
    if ok:
        print("ALL TESTS PASSED — Pipeline should work")
    else:
        print("SOME TESTS FAILED — Fix issues before running pipeline")
        sys.exit(1)
    print("=" * 60)


if __name__ == "__main__":
    main()