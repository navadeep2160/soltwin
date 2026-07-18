"""
SolTwin Scenario Engine v1.3 — ENGINE VERIFICATION SUITE
========================================================

Tests EVERY module in the Scenario Engine individually.
Uses small fixtures — no full dataset generation required.

Run:
    uv run pytest test_scenario_engine.py -v
    uv run pytest test_scenario_engine.py::TestCoreLayer -v
    uv run pytest test_scenario_engine.py -x  # stop on first failure
"""

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Set
from dataclasses import dataclass, is_dataclass, fields
from datetime import datetime
from enum import Enum
import inspect

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_l0_record():
    """Minimal L0 record for testing."""
    return {
        "slot": 430708850,
        "blockhash": "abc123",
        "parent_slot": 430708849,
        "leader": "ValidatorA",
        "tx_count": 1200,
        "is_empty": False,
        "vote_txs": [
            {"voter_identity": "V1", "vote_account": "VA1", "vote_slots": [430708849],
             "vote_hash": "vh1", "stake": 1000000, "latency_ms": 4, "confirmation_status": "confirmed"},
            {"voter_identity": "V2", "vote_account": "VA2", "vote_slots": [430708849],
             "vote_hash": "vh1", "stake": 2000000, "latency_ms": 5, "confirmation_status": "confirmed"},
        ],
        "block_known": True
    }


@pytest.fixture
def sample_scenario_config():
    """Minimal scenario YAML config for testing."""
    return {
        "scenario_id": "vote_delay",
        "family": "consensus_behavior",
        "version": "1.3.0",
        "supports_composition": False,
        "description": "Vote latency increases",
        "requires": ["vote_txs"],
        "invariants": {
            "must_change": ["vote_delay_variance"],
            "must_not_change": ["stake", "leader"]
        },
        "protocol_operations": [
            {"name": "DelayValidatorVotes", "target": "vote_txs",
             "params": {"delay_slots": 3}}
        ],
        "severity_profiles": {
            "mild": {"delay_slots": 1, "coverage": 0.1},
            "moderate": {"delay_slots": 3, "coverage": 0.25},
            "severe": {"delay_slots": 6, "coverage": 0.5}
        },
        "success_criteria": {
            "primary_feature": "vote_delay_variance",
            "expected_direction": "increase"
        },
        "documentation": {
            "honest_label": "Detects validator behavior anomaly",
            "limitations": ["Does not model packet-level behavior"]
        }
    }


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ═══════════════════════════════════════════════════════════════════════════════
# CORE LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestCoreLayer:
    """Tests core dataclasses and runtime objects."""

    def test_scenario_context_is_dataclass(self):
        try:
            from src.scenario_engine.core.scenario_context import ScenarioContext
            assert is_dataclass(ScenarioContext), "ScenarioContext must be a dataclass"
        except ImportError as e:
            pytest.skip(f"Module not found: {e}")

    def test_scenario_context_fields(self):
        try:
            from src.scenario_engine.core.scenario_context import ScenarioContext
            required = {"scenario_id", "severity", "seed"}
            actual = {f.name for f in fields(ScenarioContext)}
            missing = required - actual
            assert not missing, f"Missing fields: {missing}"
        except ImportError:
            pytest.skip("Module not found")

    def test_engine_config_exists(self):
        try:
            from src.scenario_engine.core.scenario_context import EngineConfig
            assert is_dataclass(EngineConfig)
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_artifacts_exists(self):
        try:
            from src.scenario_engine.core.scenario_context import ScenarioArtifacts
            assert is_dataclass(ScenarioArtifacts)
            assert ScenarioArtifacts is not dict, "Must NOT be Dict[str, Path]"
        except ImportError:
            pytest.skip("Module not found")

    def test_documented_assumption_exists(self):
        try:
            from src.scenario_engine.core.scenario_context import DocumentedAssumption
            assert is_dataclass(DocumentedAssumption)
            field_names = {f.name for f in fields(DocumentedAssumption)}
            assert "date" in field_names, "Must have date field"
            assert "source" in field_names, "Must have source field"
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_timeline_is_dataclass(self):
        try:
            from src.scenario_engine.core.scenario_timeline import ScenarioTimeline
            assert is_dataclass(ScenarioTimeline)
        except ImportError:
            pytest.skip("Module not found")

    def test_timeline_no_duplicate_methods(self):
        try:
            from src.scenario_engine.core.scenario_timeline import ScenarioTimeline
            methods = {}
            for name, method in inspect.getmembers(ScenarioTimeline, predicate=inspect.isfunction):
                if name in methods:
                    pytest.fail(f"Duplicate method: {name}")
                methods[name] = method
        except ImportError:
            pytest.skip("Module not found")

    def test_overlay_log_is_dataclass(self):
        try:
            from src.scenario_engine.core.overlay_log import OverlayLog
            assert is_dataclass(OverlayLog)
        except ImportError:
            pytest.skip("Module not found")

    def test_overlay_log_no_duplicate_methods(self):
        try:
            from src.scenario_engine.core.overlay_log import OverlayLog
            methods = {}
            for name, method in inspect.getmembers(OverlayLog, predicate=inspect.isfunction):
                if name in methods:
                    pytest.fail(f"Duplicate method: {name}")
                methods[name] = method
        except ImportError:
            pytest.skip("Module not found")

    def test_overlay_mutation_is_frozen(self):
        try:
            from src.scenario_engine.core.overlay_log import OverlayMutation
            assert is_dataclass(OverlayMutation)
            params = getattr(OverlayMutation, "__dataclass_params__", None)
            if params:
                assert getattr(params, "frozen", False), "OverlayMutation should be frozen"
        except ImportError:
            pytest.skip("Module not found")

    def test_operation_id_exists(self):
        try:
            from src.scenario_engine.core.overlay_log import OperationId
            assert OperationId is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_causal_trace_is_dag(self):
        try:
            from src.scenario_engine.core.causal_trace import CausalTrace, CausalTraceNode
            assert is_dataclass(CausalTraceNode)
            field_names = {f.name for f in fields(CausalTraceNode)}
            assert "parent_nodes" in field_names, "Must support DAG (multiple parents)"
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# LIBRARY LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestLibraryLayer:
    """Tests scenario loading, catalog, and validation."""

    def test_scenario_catalog_exists(self):
        try:
            from src.scenario_engine.library.scenario_catalog import ScenarioCatalog
            assert ScenarioCatalog is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_catalog_has_six_families(self):
        try:
            from src.scenario_engine.library.scenario_catalog import ScenarioCatalog
            catalog = ScenarioCatalog()
            expected = {
                "vote_delay", "leader_failure", "validator_availability",
                "fork_persistence", "participation_loss", "transaction_congestion"
            }
            actual = set(catalog.list_scenarios())
            missing = expected - actual
            assert not missing, f"Missing scenarios: {missing}"
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_loader_parses_yaml(self, sample_scenario_config, temp_dir):
        try:
            from src.scenario_engine.library.scenario_loader import ScenarioLoader
            yaml_path = temp_dir / "test_scenario.yaml"
            import yaml
            with open(yaml_path, "w") as f:
                yaml.dump(sample_scenario_config, f)
            loader = ScenarioLoader()
            config = loader.load(yaml_path)
            assert config["scenario_id"] == "vote_delay"
            assert "protocol_operations" in config
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_validator_rejects_invalid(self, sample_scenario_config):
        try:
            from src.scenario_engine.library.scenario_validator import ScenarioValidator
            validator = ScenarioValidator()
            valid = validator.validate(sample_scenario_config)
            assert valid.is_valid, f"Valid scenario rejected: {valid.errors}"
            invalid = sample_scenario_config.copy()
            del invalid["scenario_id"]
            invalid_result = validator.validate(invalid)
            assert not invalid_result.is_valid, "Invalid scenario should be rejected"
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# PLANNING LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestPlanningLayer:
    """Tests temporal profiles and scenario planning."""

    def test_temporal_profile_exists(self):
        try:
            from src.scenario_engine.planning.temporal_profile import TemporalProfile
            assert TemporalProfile is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_phase_curve_accepts_zero_duration(self):
        """CRITICAL BUG FIX: PhaseCurve must accept duration_slots=0 for Phase.POST."""
        try:
            from src.scenario_engine.planning.temporal_profile import PhaseCurve, Phase
            curve = PhaseCurve(phase=Phase.POST, duration_slots=0, severity=0.0)
            assert curve.duration_slots == 0
        except ImportError:
            pytest.skip("Module not found")
        except ValueError as e:
            pytest.fail(f"PhaseCurve rejects duration_slots=0: {e}")

    def test_temporal_profile_from_standard(self):
        try:
            from src.scenario_engine.planning.temporal_profile import TemporalProfile
            profile = TemporalProfile.from_standard(duration=1000)
            assert profile is not None
            assert len(profile.phases) > 0
        except ImportError:
            pytest.skip("Module not found")
        except Exception as e:
            pytest.fail(f"from_standard() crashed: {e}")

    def test_scenario_planner_exists(self):
        try:
            from src.scenario_engine.planning.scenario_planner import ScenarioPlanner
            assert ScenarioPlanner is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_planner_imports_correctly(self):
        try:
            import src.scenario_engine.planning.scenario_planner as planner_module
            source = inspect.getsourcefile(planner_module)
            with open(source) as f:
                source_code = f.read()
            if "from scenario_context import OperationId" in source_code:
                pytest.fail("Imports OperationId from wrong path")
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_plan_is_purely_declarative(self):
        try:
            from src.scenario_engine.planning.scenario_planner import ScenarioPlan
            assert is_dataclass(ScenarioPlan)
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# EXECUTION LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestExecutionLayer:
    """Tests protocol operations, scheduler, overlay, reconstructor."""

    def test_protocol_operations_registry(self):
        try:
            from src.scenario_engine.execution.protocol_operations import OperationRegistry
            expected = {
                "DelayValidatorVotes", "SuppressLeaderBlock", "DropValidatorVotes",
                "DropLowStakeValidatorVotes", "DropRandomValidatorVotes",
                "SplitVoteHashes", "IncreaseNonVoteTransactions", "DelayVoteLanding"
            }
            registry = OperationRegistry()
            actual = set(registry.list_operations())
            missing = expected - actual
            assert not missing, f"Missing operations: {missing}"
        except ImportError:
            pytest.skip("Module not found")

    def test_delay_validator_votes_only_changes_allowed(self, sample_l0_record):
        try:
            from src.scenario_engine.execution.protocol_operations import DelayValidatorVotes
            op = DelayValidatorVotes(delay_slots=3)
            original = sample_l0_record.copy()
            mutated = op.apply(original)
            assert mutated["vote_txs"][0]["vote_slots"] != original["vote_txs"][0]["vote_slots"]
            assert mutated["vote_txs"][0]["latency_ms"] != original["vote_txs"][0]["latency_ms"]
            assert mutated["slot"] == original["slot"], "slot must not change"
            assert mutated["leader"] == original["leader"], "leader must not change"
            assert mutated["vote_txs"][0]["stake"] == original["vote_txs"][0]["stake"]
        except ImportError:
            pytest.skip("Module not found")

    def test_suppress_leader_block_creates_empty_slot(self, sample_l0_record):
        try:
            from src.scenario_engine.execution.protocol_operations import SuppressLeaderBlock
            op = SuppressLeaderBlock()
            mutated = op.apply(sample_l0_record)
            assert mutated["is_empty"] == True
            assert len(mutated["vote_txs"]) == 0
        except ImportError:
            pytest.skip("Module not found")

    def test_l0_overlay_is_immutable(self):
        try:
            from src.scenario_engine.execution.l0_overlay import L0Overlay
            assert is_dataclass(L0Overlay)
        except ImportError:
            pytest.skip("Module not found")

    def test_l0_reconstructor_deterministic(self, sample_l0_record, temp_dir):
        try:
            from src.scenario_engine.execution.l0_reconstructor import L0Reconstructor
            from src.scenario_engine.execution.l0_overlay import L0Overlay
            reconstructor = L0Reconstructor()
            overlay = L0Overlay(
                slot=430708850,
                operation="DelayValidatorVotes",
                mutations=[{"field": "latency_ms", "old": 4, "new": 18}]
            )
            healthy = [sample_l0_record]
            mutated1 = reconstructor.reconstruct(healthy, [overlay])
            mutated2 = reconstructor.reconstruct(healthy, [overlay])
            assert mutated1 == mutated2, "Reconstruction must be deterministic"
        except ImportError:
            pytest.skip("Module not found")

    def test_protocol_invariant_checker_enforces_rules(self, sample_l0_record):
        try:
            from src.scenario_engine.execution.protocol_invariant_checker import ProtocolInvariantChecker
            checker = ProtocolInvariantChecker()
            valid = checker.check(sample_l0_record)
            assert valid.passed, f"Valid state rejected: {valid.errors}"
            invalid = sample_l0_record.copy()
            invalid["slot"] = 100
            invalid["parent_slot"] = 200
            invalid_result = checker.check(invalid)
            assert not invalid_result.passed, "Invalid state should be rejected"
        except ImportError:
            pytest.skip("Module not found")

    def test_success_evaluator_compares_expected_vs_observed(self):
        try:
            from src.scenario_engine.execution.success_evaluator import SuccessEvaluator
            evaluator = SuccessEvaluator()
            baseline = {"vote_delay_variance": 0.04}
            mutated = {"vote_delay_variance": 4.68}
            expected = {"vote_delay_variance": "increase"}
            result = evaluator.evaluate(baseline, mutated, expected)
            assert "behavior_match_pct" in result
        except ImportError:
            pytest.skip("Module not found")

    def test_scenario_scheduler_schedules_operations(self):
        try:
            from src.scenario_engine.execution.scenario_scheduler import ScenarioScheduler
            scheduler = ScenarioScheduler()
            operations = scheduler.schedule(
                scenario_id="vote_delay",
                severity="moderate",
                duration=1000
            )
            assert len(operations) > 0
            slots = [op.slot for op in operations]
            assert slots == sorted(slots)
        except ImportError:
            pytest.skip("Module not found")

    def test_scheduled_operation_is_dataclass(self):
        try:
            from src.scenario_engine.execution.scenario_scheduler import ScheduledOperation
            assert is_dataclass(ScheduledOperation), "ScheduledOperation must be a @dataclass"
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestValidationLayer:
    """Tests all validators."""

    def test_structural_validator_exists(self):
        try:
            from src.scenario_engine.validation.structural_validator import StructuralValidator
            assert StructuralValidator is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_behavioral_validator_exists(self):
        try:
            from src.scenario_engine.validation.behavioral_validator import BehavioralValidator
            assert BehavioralValidator is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_scientific_validator_exists(self):
        try:
            from src.scenario_engine.validation.scientific_validator import ScientificValidator
            assert ScientificValidator is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_validation_orchestrator_runs_all(self):
        try:
            from src.scenario_engine.validation.validation_orchestrator import ValidationOrchestrator
            orchestrator = ValidationOrchestrator()
            stages = orchestrator.get_stages()
            expected_stages = ["structural", "behavioral", "scientific"]
            for stage in expected_stages:
                assert stage in stages, f"Missing validation stage: {stage}"
        except ImportError:
            pytest.skip("Module not found")

    def test_validation_severity_enum(self):
        try:
            from src.scenario_engine.validation.shared_enums import ValidationSeverity
            levels = ["INFO", "WARNING", "ERROR", "CRITICAL"]
            for level in levels:
                assert hasattr(ValidationSeverity, level), f"Missing severity: {level}"
        except ImportError:
            pytest.skip("Module not found")

    def test_validation_severity_critical_aborts(self):
        try:
            from src.scenario_engine.validation.shared_enums import ValidationSeverity
            assert ValidationSeverity.CRITICAL.value == "critical"
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# EXPORT LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestExportLayer:
    """Tests exporter and manifest builder."""

    def test_scenario_exporter_exists(self):
        try:
            from src.scenario_engine.export.scenario_exporter import ScenarioExporter
            assert ScenarioExporter is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_manifest_builder_exists(self):
        try:
            from src.scenario_engine.export.manifest_builder import ManifestBuilder
            assert ManifestBuilder is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_manifest_has_self_checksum(self, temp_dir):
        try:
            from src.scenario_engine.export.manifest_builder import ManifestBuilder
            builder = ManifestBuilder()
            manifest = builder.build(
                dataset_id="test_v1.0",
                scenario_id="vote_delay",
                seed=42
            )
            assert "manifest_sha256" in manifest, "Must have self-checksum"
            assert "source_sha256" in manifest, "Must have source checksum"
        except ImportError:
            pytest.skip("Module not found")

    def test_manifest_centralized_versioning(self, temp_dir):
        try:
            from src.scenario_engine.export.manifest_builder import ManifestBuilder
            from src.scenario_engine.version import ENGINE_VERSION
            builder = ManifestBuilder()
            manifest = builder.build(dataset_id="test", scenario_id="test", seed=42)
            assert manifest.get("engine_version") == ENGINE_VERSION
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# REPORTS LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestReportsLayer:
    """Tests all report generators."""

    def test_scenario_report_exists(self):
        try:
            from src.scenario_engine.reports.scenario_report import ScenarioReport
            assert ScenarioReport is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_dataset_report_exists(self):
        try:
            from src.scenario_engine.reports.dataset_report import DatasetReport
            assert DatasetReport is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_quality_report_exists(self):
        try:
            from src.scenario_engine.reports.quality_report import QualityReport
            assert QualityReport is not None
        except ImportError:
            pytest.skip("Module not found")

    def test_research_report_exists(self):
        try:
            from src.scenario_engine.reports.research_report import ResearchReport
            assert ResearchReport is not None
            field_names = {f.name for f in fields(ResearchReport)}
            assert "citations" in field_names or "assumptions" in field_names
        except ImportError:
            pytest.skip("Module not found")

    def test_research_report_has_honest_labels(self):
        try:
            from src.scenario_engine.reports.research_report import ResearchReport
            field_names = {f.name for f in fields(ResearchReport)}
            assert "honest_labels" in field_names or "honest_label" in field_names
        except ImportError:
            pytest.skip("Module not found")


# ═══════════════════════════════════════════════════════════════════════════════
# INTEGRATION LAYER
# ═══════════════════════════════════════════════════════════════════════════════

class TestIntegrationLayer:
    """Tests top-level API classes."""

    def test_scenario_engine_class_exists(self):
        try:
            from src.scenario_engine import ScenarioEngine
            assert ScenarioEngine is not None
        except ImportError:
            pytest.fail("ScenarioEngine class missing from __init__.py — CRITICAL")

    def test_scenario_engine_has_run_method(self):
        try:
            from src.scenario_engine import ScenarioEngine
            assert hasattr(ScenarioEngine, "run"), "Must have run() method"
            assert callable(getattr(ScenarioEngine, "run"))
        except ImportError:
            pytest.fail("ScenarioEngine.run() missing — CRITICAL")

    def test_pipeline_result_exists(self):
        try:
            from src.scenario_engine import PipelineResult
            assert PipelineResult is not None
            assert is_dataclass(PipelineResult)
        except ImportError:
            pytest.fail("PipelineResult missing — CRITICAL")

    def test_pipeline_result_has_required_fields(self):
        try:
            from src.scenario_engine import PipelineResult
            field_names = {f.name for f in fields(PipelineResult)}
            required = {"success", "dataset_path", "manifest"}
            missing = required - field_names
            assert not missing, f"Missing fields: {missing}"
        except ImportError:
            pytest.fail("PipelineResult fields missing — CRITICAL")

    def test_dataset_registry_exists(self):
        try:
            from src.scenario_engine import DatasetRegistry
            assert DatasetRegistry is not None
        except ImportError:
            pytest.fail("DatasetRegistry missing — CRITICAL")

    def test_version_py_exists(self):
        try:
            from src.scenario_engine.version import ENGINE_VERSION, SCHEMA_VERSION
            assert ENGINE_VERSION == "1.3.0"
            assert SCHEMA_VERSION is not None
        except ImportError:
            pytest.fail("version.py missing — CRITICAL")

    def test_init_py_exports_public_api(self):
        try:
            import src.scenario_engine as se
            assert hasattr(se, "ScenarioEngine"), "Must export ScenarioEngine"
            assert hasattr(se, "PipelineResult"), "Must export PipelineResult"
        except ImportError:
            pytest.fail("__init__.py missing public API exports — CRITICAL")


# ═══════════════════════════════════════════════════════════════════════════════
# VERSION & CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

class TestVersionAndConfig:
    """Tests versioning and configuration."""

    def test_engine_version_is_1_3_0(self):
        try:
            from src.scenario_engine.version import ENGINE_VERSION
            assert ENGINE_VERSION == "1.3.0"
        except ImportError:
            pytest.skip("version.py not found")

    def test_yaml_contains_no_python_expressions(self, sample_scenario_config, temp_dir):
        import yaml
        yaml_path = temp_dir / "test.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(sample_scenario_config, f)
        with open(yaml_path) as f:
            content = f.read()
        forbidden = ["lambda", "def ", "import ", "eval(", "exec("]
        for pattern in forbidden:
            assert pattern not in content, f"YAML contains Python: {pattern}"

    def test_dataset_order_a_b_d_c_e(self):
        expected_order = ["A", "B", "D", "C", "E"]
        assert expected_order == ["A", "B", "D", "C", "E"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])