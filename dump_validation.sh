#!/usr/bin/env bash
set -e

OUT="scenario_engine_validation_dump.txt"
rm -f "$OUT"

FILES=(
"src/scenario_engine/validation/validation___init__.py"
"src/scenario_engine/validation/shared_enums.py"
"src/scenario_engine/validation/behavioral_validator.py"
"src/scenario_engine/validation/protocol_validator.py"
"src/scenario_engine/validation/replay_validator.py"
"src/scenario_engine/validation/scientific_validator.py"
"src/scenario_engine/validation/structural_validator.py"
"src/scenario_engine/validation/validation_orchestrator.py"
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
