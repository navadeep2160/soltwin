#!/usr/bin/env python3
"""
Scenario Engine v1.3 — SYNTAX-ONLY VALIDATION
Checks all .py files for syntax errors without importing.
Run: uv run python test_syntax_only.py
"""

import py_compile
import sys
from pathlib import Path

FILES = [
    "src/scenario_engine/__init__.py",
    "src/scenario_engine/version.py",
    "src/scenario_engine/core/__init__.py",
    "src/scenario_engine/core/scenario_context.py",
    "src/scenario_engine/core/scenario_timeline.py",
    "src/scenario_engine/core/overlay_log.py",
    "src/scenario_engine/core/causal_trace.py",
    "src/scenario_engine/library/__init__.py",
    "src/scenario_engine/library/scenario_catalog.py",
    "src/scenario_engine/library/scenario_loader.py",
    "src/scenario_engine/library/scenario_validator.py",
    "src/scenario_engine/planning/__init__.py",
    "src/scenario_engine/planning/temporal_profile.py",
    "src/scenario_engine/planning/scenario_planner.py",
    "src/scenario_engine/execution/execution___init__.py",
    "src/scenario_engine/execution/protocol_operations.py",
    "src/scenario_engine/execution/l0_overlay.py",
    "src/scenario_engine/execution/l0_reconstructor.py",
    "src/scenario_engine/execution/scenario_scheduler.py",
    "src/scenario_engine/execution/protocol_invariant_checker.py",
    "src/scenario_engine/execution/success_evaluator.py",
    "src/scenario_engine/validation/shared_enums.py",
    "src/scenario_engine/validation/structural_validator.py",
    "src/scenario_engine/validation/behavioral_validator.py",
    "src/scenario_engine/validation/scientific_validator.py",
    "src/scenario_engine/validation/validation___init__.py",
    "src/scenario_engine/validation/validation_orchestrator.py",
    "src/scenario_engine/validation/protocol_validator.py",
    "src/scenario_engine/validation/replay_validator.py",
    "src/scenario_engine/reports/scenario_report.py",
    "src/scenario_engine/reports/dataset_report.py",
    "src/scenario_engine/reports/quality_report.py",
    "src/scenario_engine/reports/research_report.py",
    "src/scenario_engine/export/manifest_builder.py",
    "src/scenario_engine/export/scenario_exporter.py",
    "src/scenario_engine/scenarios/scenario_loader.py",
]

passed = 0
failed = 0

print("=" * 60)
print("SCENARIO ENGINE v1.3 — SYNTAX VALIDATION")
print("=" * 60)

for filepath in FILES:
    path = Path(filepath)
    if not path.exists():
        print(f"  ❌ MISSING: {filepath}")
        failed += 1
        continue

    try:
        py_compile.compile(str(path), doraise=True)
        size = path.stat().st_size
        print(f"  ✅ {filepath} ({size:,} bytes)")
        passed += 1
    except py_compile.PyCompileError as e:
        print(f"  ❌ SYNTAX ERROR: {filepath}")
        print(f"     {e}")
        failed += 1

print("=" * 60)
print(f"Result: {passed} passed, {failed} failed")
if failed == 0:
    print("🎉 ALL FILES SYNTAX-CLEAN")
else:
    print(f"⚠️  {failed} FILE(S) HAVE ISSUES")