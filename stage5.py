from pathlib import Path

FILES = [
    "src/scenario_engine/library/scenario_loader.py",
    "src/scenario_engine/planning/scenario_planner.py",
    "src/scenario_engine/execution/scenario_scheduler.py",
    "src/scenario_engine/execution/l0_reconstructor.py",
    "src/scenario_engine/execution/l0_overlay.py",
    "src/scenario_engine/validation/validation_orchestrator.py",
    "src/scenario_engine/export/scenario_exporter.py",
]

OUTPUT = Path("stage5_source_dump.txt")

with OUTPUT.open("w", encoding="utf-8") as out:
    for file in FILES:
        out.write("=" * 100 + "\n")
        out.write(f"FILE: {file}\n")
        out.write("=" * 100 + "\n\n")

        path = Path(file)

        if not path.exists():
            out.write("<<< FILE NOT FOUND >>>\n\n")
            continue

        out.write(path.read_text(encoding="utf-8", errors="ignore"))
        out.write("\n\n")

print(f"Dump complete: {OUTPUT}")