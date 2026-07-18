#!/usr/bin/env bash
set -e

OUT="scenario_engine_library_dump.txt"
rm -f "$OUT"

FILES=(
"src/scenario_engine/library/__init__.py"
"src/scenario_engine/library/scenario_catalog.py"
"src/scenario_engine/library/scenario_loader.py"
"src/scenario_engine/library/scenario_validator.py"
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

echo "Dump written to $OUT"
echo "Files dumped: $(grep '^FILE:' "$OUT" | wc -l)"
