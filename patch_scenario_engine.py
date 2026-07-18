#!/usr/bin/env python3
"""
Quick patch script for Scenario Engine v1.3
Fixes the two known issues:
  1. scenario_timeline.py line 168: extra ')'
  2. __init__.py: wrong import paths (missing .core. prefix)

Run: uv run python patch_scenario_engine.py
"""

from pathlib import Path

def fix_scenario_timeline():
    path = Path("src/scenario_engine/core/scenario_timeline.py")
    if not path.exists():
        print(f"❌ {path} not found")
        return False

    content = path.read_text()
    original = "return any(e.slot == slot for e in self.events))"
    fixed = "return any(e.slot == slot for e in self.events)"

    if original not in content:
        # Maybe already fixed or different variant
        if fixed in content:
            print(f"  ℹ️  {path} already fixed")
            return True
        print(f"  ⚠️  Pattern not found in {path} — manual check needed")
        return False

    content = content.replace(original, fixed)
    path.write_text(content)
    print(f"  ✅ Fixed extra ')' in {path}")
    return True

def fix_top_init():
    path = Path("src/scenario_engine/__init__.py")
    if not path.exists():
        print(f"❌ {path} not found")
        return False

    content = path.read_text()

    # Check if already fixed
    if "from .core.scenario_context import" in content:
        print(f"  ℹ️  {path} already fixed")
        return True

    # Replace flat imports with subpackage imports
    replacements = [
        ("from .scenario_context import", "from .core.scenario_context import"),
        ("from .scenario_timeline import", "from .core.scenario_timeline import"),
        ("from .overlay_log import", "from .core.overlay_log import"),
        ("from .causal_trace import", "from .core.causal_trace import"),
        ("from .scenario_catalog import", "from .library.scenario_catalog import"),
        ("from .scenario_loader import", "from .library.scenario_loader import"),
        ("from .scenario_validator import", "from .library.scenario_validator import"),
        ("from .temporal_profile import", "from .planning.temporal_profile import"),
        ("from .scenario_planner import", "from .planning.scenario_planner import"),
        ("from .shared_enums import", "from .validation.shared_enums import"),
        ("from .structural_validator import", "from .validation.structural_validator import"),
        ("from .behavioral_validator import", "from .validation.behavioral_validator import"),
        ("from .scientific_validator import", "from .validation.scientific_validator import"),
        ("from .manifest_builder import", "from .export.manifest_builder import"),
        ("from .scenario_exporter import", "from .export.scenario_exporter import"),
        ("from .scenario_report import", "from .reports.scenario_report import"),
        ("from .dataset_report import", "from .reports.dataset_report import"),
        ("from .quality_report import", "from .reports.quality_report import"),
        ("from .research_report import", "from .reports.research_report import"),
    ]

    count = 0
    for old, new in replacements:
        if old in content:
            content = content.replace(old, new)
            count += 1

    if count > 0:
        path.write_text(content)
        print(f"  ✅ Fixed {count} import path(s) in {path}")
        return True
    else:
        print(f"  ⚠️  No matching imports found in {path}")
        return False

def fix_core_init():
    path = Path("src/scenario_engine/core/__init__.py")
    if not path.exists():
        print(f"❌ {path} not found")
        return False

    content = path.read_text()

    # Check if it has broken imports (trying to import from parent)
    if "from .scenario_context import" in content:
        # Already correct (relative to core/)
        print(f"  ℹ️  {path} looks correct")
        return True

    if "from scenario_context import" in content or "import scenario_context" in content:
        print(f"  ⚠️  {path} may have broken imports — manual check needed")
        return False

    print(f"  ℹ️  {path} OK")
    return True

print("=" * 60)
print("SCENARIO ENGINE v1.3 — PATCH SCRIPT")
print("=" * 60)

print("\n1. Fixing scenario_timeline.py...")
fix_scenario_timeline()

print("\n2. Fixing __init__.py...")
fix_top_init()

print("\n3. Checking core/__init__.py...")
fix_core_init()

print("\n" + "=" * 60)
print("Done. Re-run test_syntax_only.py and test_scenario_engine_full.py")
print("=" * 60)