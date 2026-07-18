#!/usr/bin/env python3
"""
Scenario Engine v1.3 — COMPREHENSIVE MODULE TEST
Tests every module, class, and key function across all layers.
Run: uv run python test_scenario_engine_full.py
"""

import sys
import traceback
import inspect
from pathlib import Path
from datetime import datetime

# ─── CONFIG ───
REPORT_WIDTH = 78
PASS = "✅"
FAIL = "❌"
WARN = "⚠️"
INFO = "ℹ️"

results = {
    "passed": [],
    "failed": [],
    "warnings": [],
    "info": [],
}

def log(category, message):
    if category == "pass":
        results["passed"].append(message)
        print(f"  {PASS} {message}")
    elif category == "fail":
        results["failed"].append(message)
        print(f"  {FAIL} {message}")
    elif category == "warn":
        results["warnings"].append(message)
        print(f"  {WARN} {message}")
    elif category == "info":
        results["info"].append(message)
        print(f"  {INFO} {message}")

def section(title):
    print(f"\n{'='*REPORT_WIDTH}")
    print(f"  {title}")
    print(f"{'='*REPORT_WIDTH}")

def subsection(title):
    print(f"\n  ── {title} ──")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0: PYTHON ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 0: PYTHON ENVIRONMENT")

print(f"  Python: {sys.version}")
print(f"  Executable: {sys.executable}")

try:
    import numpy as np
    log("pass", f"numpy {np.__version__}")
except Exception as e:
    log("fail", f"numpy: {e}")

try:
    import pandas as pd
    log("pass", f"pandas {pd.__version__}")
except Exception as e:
    log("fail", f"pandas: {e}")

try:
    import pyarrow
    log("pass", f"pyarrow {pyarrow.__version__}")
except Exception as e:
    log("warn", f"pyarrow: {e}")

try:
    import scipy
    log("pass", f"scipy {scipy.__version__}")
except Exception as e:
    log("warn", f"scipy: {e}")

try:
    import torch
    log("pass", f"torch {torch.__version__}")
except Exception as e:
    log("warn", f"torch: {e}")

try:
    import yaml
    log("pass", f"PyYAML available")
except Exception as e:
    log("fail", f"PyYAML: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: VERSION MODULE
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 1: VERSION MODULE")

try:
    from src.scenario_engine import version
    members = [m for m in dir(version) if not m.startswith('_')]
    log("pass", f"version module loaded: {members}")

    # Check for expected constants
    expected = ['ENGINE_VERSION', 'SCHEMA_VERSION', 'MANIFEST_VERSION']
    for const in expected:
        if hasattr(version, const):
            val = getattr(version, const)
            log("pass", f"  {const} = '{val}'")
        else:
            log("warn", f"  {const} missing")
except Exception as e:
    log("fail", f"version module: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: CORE LAYER (4 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 2: CORE LAYER")

subsection("scenario_context.py")
try:
    from src.scenario_engine.core import scenario_context
    classes = [name for name, obj in inspect.getmembers(scenario_context, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected_classes = ['ScenarioContext', 'EngineConfig', 'ScenarioArtifacts', 'ScenarioRun']
    for cls_name in expected_classes:
        if hasattr(scenario_context, cls_name):
            cls = getattr(scenario_context, cls_name)
            log("pass", f"  {cls_name} defined")
            # Check if dataclass
            if hasattr(cls, '__dataclass_fields__'):
                fields = list(cls.__dataclass_fields__.keys())
                log("info", f"    fields: {fields}")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"scenario_context: {e}")
    traceback.print_exc()

subsection("scenario_timeline.py")
try:
    from src.scenario_engine.core import scenario_timeline
    classes = [name for name, obj in inspect.getmembers(scenario_timeline, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['TimelinePhase', 'TimelineEvent', 'ScenarioTimeline']
    for cls_name in expected:
        if hasattr(scenario_timeline, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"scenario_timeline: {e}")
    traceback.print_exc()

subsection("overlay_log.py")
try:
    from src.scenario_engine.core import overlay_log
    classes = [name for name, obj in inspect.getmembers(overlay_log, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['OperationId', 'OverlayMutation', 'L0Overlay', 'OverlayLog']
    for cls_name in expected:
        if hasattr(overlay_log, cls_name):
            cls = getattr(overlay_log, cls_name)
            log("pass", f"  {cls_name} defined")
            if hasattr(cls, '__dataclass_fields__'):
                fields = list(cls.__dataclass_fields__.keys())
                log("info", f"    fields: {fields}")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"overlay_log: {e}")
    traceback.print_exc()

subsection("causal_trace.py")
try:
    from src.scenario_engine.core import causal_trace
    classes = [name for name, obj in inspect.getmembers(causal_trace, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['CausalTraceNode', 'CausalTrace']
    for cls_name in expected:
        if hasattr(causal_trace, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"causal_trace: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: LIBRARY LAYER (3 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 3: LIBRARY LAYER")

subsection("scenario_catalog.py")
try:
    from src.scenario_engine.library import scenario_catalog
    classes = [name for name, obj in inspect.getmembers(scenario_catalog, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['CatalogEntry', 'ScenarioCatalog']
    for cls_name in expected:
        if hasattr(scenario_catalog, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"scenario_catalog: {e}")
    traceback.print_exc()

subsection("scenario_loader.py")
try:
    from src.scenario_engine.library import scenario_loader
    classes = [name for name, obj in inspect.getmembers(scenario_loader, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    # Check if it can load YAML
    if hasattr(scenario_loader, 'load_scenario'):
        log("pass", "  load_scenario() function exists")
    else:
        log("warn", "  load_scenario() NOT found")
except Exception as e:
    log("fail", f"scenario_loader: {e}")
    traceback.print_exc()

subsection("scenario_validator.py")
try:
    from src.scenario_engine.library import scenario_validator
    classes = [name for name, obj in inspect.getmembers(scenario_validator, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['ValidationSeverity', 'ValidationReport', 'ScenarioValidator']
    for cls_name in expected:
        if hasattr(scenario_validator, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"scenario_validator: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: PLANNING LAYER (2 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 4: PLANNING LAYER")

subsection("temporal_profile.py")
try:
    from src.scenario_engine.planning import temporal_profile
    classes = [name for name, obj in inspect.getmembers(temporal_profile, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['PhaseTemplate', 'TemporalProfile']
    for cls_name in expected:
        if hasattr(temporal_profile, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"temporal_profile: {e}")
    traceback.print_exc()

subsection("scenario_planner.py")
try:
    from src.scenario_engine.planning import scenario_planner
    classes = [name for name, obj in inspect.getmembers(scenario_planner, inspect.isclass)]
    log("pass", f"Classes: {classes}")

    expected = ['ScenarioPlan', 'CompositeScenarioPlan', 'ScenarioPlanner']
    for cls_name in expected:
        if hasattr(scenario_planner, cls_name):
            log("pass", f"  {cls_name} defined")
        else:
            log("warn", f"  {cls_name} NOT found")
except Exception as e:
    log("fail", f"scenario_planner: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: EXECUTION LAYER (7 modules — FROZEN)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 5: EXECUTION LAYER (FROZEN)")

execution_modules = [
    ('protocol_operations', ['ProtocolOperation', 'DelayValidatorVotes', 'SuppressLeaderBlock', 
                             'DropValidatorVotes', 'DropLowStakeValidatorVotes', 'DropRandomValidatorVotes',
                             'SplitVoteHashes', 'IncreaseNonVoteTransactions', 'DelayVoteLanding']),
    ('l0_overlay', ['L0OverlayEngine']),
    ('l0_reconstructor', ['L0Reconstructor']),
    ('scenario_scheduler', ['ScenarioScheduler', 'ScenarioDefinition', 'ScheduledOperation']),
    ('protocol_invariant_checker', ['ProtocolInvariantChecker']),
    ('success_evaluator', ['SuccessEvaluator']),
]

for mod_name, expected_classes in execution_modules:
    subsection(f"{mod_name}.py")
    try:
        mod = __import__(f'src.scenario_engine.execution.{mod_name}', fromlist=[mod_name])
        classes = [name for name, obj in inspect.getmembers(mod, inspect.isclass)]
        log("pass", f"Loaded: {classes}")

        for cls_name in expected_classes:
            if hasattr(mod, cls_name):
                log("pass", f"  {cls_name} defined")
            else:
                log("warn", f"  {cls_name} NOT found")
    except Exception as e:
        log("fail", f"{mod_name}: {e}")
        traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: VALIDATION LAYER (8 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 6: VALIDATION LAYER")

subsection("shared_enums.py")
try:
    from src.scenario_engine.validation import shared_enums
    enums = [name for name, obj in inspect.getmembers(shared_enums, inspect.isclass) 
             if issubclass(obj, Enum) if name != 'Enum']
    log("pass", f"Enums: {enums}")
except Exception as e:
    log("fail", f"shared_enums: {e}")

try:
    from enum import Enum
    from src.scenario_engine.validation import shared_enums

    expected_enums = ['ScenarioFamily', 'SeverityLevel', 'ValidationResult', 'Recommendation']
    for enum_name in expected_enums:
        if hasattr(shared_enums, enum_name):
            enum_cls = getattr(shared_enums, enum_name)
            members = [m.name for m in enum_cls]
            log("pass", f"  {enum_name}: {members}")
        else:
            log("warn", f"  {enum_name} NOT found")
except Exception as e:
    log("fail", f"shared_enums detail: {e}")

validation_modules = [
    ('structural_validator', ['StructuralValidator']),
    ('behavioral_validator', ['BehavioralValidator']),
    ('scientific_validator', ['ScientificValidator']),
    ('protocol_validator', ['ProtocolValidator']),
    ('replay_validator', ['ReplayValidator']),
    ('validation_orchestrator', ['ValidationOrchestrator']),
]

for mod_name, expected_classes in validation_modules:
    subsection(f"{mod_name}.py")
    try:
        mod = __import__(f'src.scenario_engine.validation.{mod_name}', fromlist=[mod_name])
        classes = [name for name, obj in inspect.getmembers(mod, inspect.isclass)]
        log("pass", f"Loaded: {classes}")

        for cls_name in expected_classes:
            if hasattr(mod, cls_name):
                log("pass", f"  {cls_name} defined")
            else:
                log("warn", f"  {cls_name} NOT found")
    except Exception as e:
        log("fail", f"{mod_name}: {e}")
        traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: REPORTS LAYER (4 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 7: REPORTS LAYER")

report_modules = [
    ('scenario_report', ['ScenarioReport']),
    ('dataset_report', ['DatasetReport']),
    ('quality_report', ['QualityReport']),
    ('research_report', ['ResearchReport']),
]

for mod_name, expected_classes in report_modules:
    subsection(f"{mod_name}.py")
    try:
        mod = __import__(f'src.scenario_engine.reports.{mod_name}', fromlist=[mod_name])
        classes = [name for name, obj in inspect.getmembers(mod, inspect.isclass)]
        log("pass", f"Loaded: {classes}")

        for cls_name in expected_classes:
            if hasattr(mod, cls_name):
                log("pass", f"  {cls_name} defined")
            else:
                log("warn", f"  {cls_name} NOT found")
    except Exception as e:
        log("fail", f"{mod_name}: {e}")
        traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: EXPORT LAYER (2 modules)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 8: EXPORT LAYER")

subsection("manifest_builder.py")
try:
    from src.scenario_engine.export import manifest_builder
    classes = [name for name, obj in inspect.getmembers(manifest_builder, inspect.isclass)]
    log("pass", f"Classes: {classes}")
except Exception as e:
    log("fail", f"manifest_builder: {e}")
    traceback.print_exc()

subsection("scenario_exporter.py")
try:
    from src.scenario_engine.export import scenario_exporter
    classes = [name for name, obj in inspect.getmembers(scenario_exporter, inspect.isclass)]
    log("pass", f"Classes: {classes}")
except Exception as e:
    log("fail", f"scenario_exporter: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9: CONFIG LAYER (YAML + loader)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 9: CONFIG LAYER")

subsection("YAML Files")
config_dir = Path("src/scenario_engine/scenarios")
expected_yaml = [
    "base_scenario.yaml",
    "severity_profiles.yaml", 
    "vote_delay.yaml",
    "leader_failure.yaml",
    "validator_availability.yaml",
    "fork_persistence.yaml",
    "participation_loss.yaml",
    "transaction_congestion.yaml",
]

for yaml_file in expected_yaml:
    path = config_dir / yaml_file
    if path.exists():
        size = path.stat().st_size
        log("pass", f"  {yaml_file} ({size:,} bytes)")
    else:
        log("fail", f"  {yaml_file} NOT FOUND")

subsection("Research YAMLs")
expected_research = [
    "research_vote_delay.yaml",
    "research_leader_failure.yaml",
    "research_validator_availability.yaml",
    "research_fork_persistence.yaml",
    "research_participation_loss.yaml",
    "research_transaction_congestion.yaml",
]

for yaml_file in expected_research:
    path = config_dir / yaml_file
    if path.exists():
        size = path.stat().st_size
        log("pass", f"  {yaml_file} ({size:,} bytes)")
    else:
        log("fail", f"  {yaml_file} NOT FOUND")

subsection("scenario_loader.py (config)")
try:
    from src.scenario_engine.scenarios import scenario_loader as config_loader
    log("pass", "Config scenario_loader loaded")
except Exception as e:
    log("fail", f"Config scenario_loader: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10: TOP-LEVEL INTEGRATION (__init__.py)
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 10: TOP-LEVEL INTEGRATION")

try:
    from src.scenario_engine import __init__ as se_init

    # Check what ScenarioEngine exposes
    if hasattr(se_init, 'ScenarioEngine'):
        log("pass", "ScenarioEngine class exported")
        cls = se_init.ScenarioEngine
        methods = [m for m in dir(cls) if not m.startswith('_')]
        log("info", f"  Methods: {methods}")
    else:
        log("fail", "ScenarioEngine NOT exported from __init__.py")

    if hasattr(se_init, 'PipelineResult'):
        log("pass", "PipelineResult exported")
    else:
        log("warn", "PipelineResult NOT exported")

except Exception as e:
    log("fail", f"Top-level __init__: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11: FUNCTIONAL TEST — Load a scenario from YAML
# ═══════════════════════════════════════════════════════════════════════════════
section("SECTION 11: FUNCTIONAL TEST — YAML Loading")

try:
    from src.scenario_engine.scenarios.scenario_loader import load_scenario

    scenario_path = Path("src/scenario_engine/scenarios/vote_delay.yaml")
    if scenario_path.exists():
        scenario = load_scenario(scenario_path)
        log("pass", f"Loaded vote_delay.yaml: {type(scenario)}")
        if hasattr(scenario, 'scenario_id'):
            log("info", f"  scenario_id: {scenario.scenario_id}")
        if hasattr(scenario, 'get'):
            log("info", f"  keys: {list(scenario.keys())[:10]}...")
    else:
        log("fail", "vote_delay.yaml not found")
except Exception as e:
    log("fail", f"YAML load test: {e}")
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
section("FINAL SUMMARY")

total_tests = len(results["passed"]) + len(results["failed"]) + len(results["warnings"])

print(f"\n  Total checks: {total_tests}")
print(f"  {PASS} Passed:   {len(results['passed'])}")
print(f"  {FAIL} Failed:   {len(results['failed'])}")
print(f"  {WARN} Warnings: {len(results['warnings'])}")
print(f"  {INFO} Info:     {len(results['info'])}")

if results["failed"]:
    print(f"\n{FAIL} FAILED ITEMS:")
    for item in results["failed"]:
        print(f"    - {item}")

if results["warnings"]:
    print(f"\n{WARN} WARNINGS:")
    for item in results["warnings"]:
        print(f"    - {item}")

success_rate = len(results["passed"]) / total_tests * 100 if total_tests > 0 else 0
print(f"\n{'='*REPORT_WIDTH}")
print(f"  Success Rate: {success_rate:.1f}%")
print(f"{'='*REPORT_WIDTH}")

if len(results["failed"]) == 0:
    print(f"\n🎉 ALL MODULES LOADED SUCCESSFULLY")
    sys.exit(0)
else:
    print(f"\n⚠️  {len(results['failed'])} FAILURE(S) DETECTED")
    sys.exit(1)