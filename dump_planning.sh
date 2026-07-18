#!/usr/bin/env bash
set -e

OUT="scenario_engine_planning_dump.txt"
rm -f "$OUT"

FILES=(
"src/scenario_engine/planning/__init__.py"
"src/scenario_engine/planning/scenario_planner.py"
"src/scenario_engine/planning/temporal_profile.py"
)

for f in "${FILES[@]}"; do
    if [ -f "$f" ]; then
        {
            echo "======================================================================"
            echo "FILE: $f"
            echo "======================================================================"
            cat "$f"
            echo
            echo
        } >> "$OUT"
    else
        {
            echo "======================================================================"
            echo "FILE: $f"
            echo "MISSING"
            echo
        } >> "$OUT"
    fi
done

echo
echo "Dump written to $OUT"
echo "Files dumped: $(grep '^FILE:' "$OUT" | wc -l)"
