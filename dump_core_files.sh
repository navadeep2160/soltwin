#!/usr/bin/env bash
set -e

OUT="scenario_engine_core_dump.txt"
> "$OUT"

FILES=(
"src/scenario_engine/version.py"
"src/scenario_engine/core/__init__.py"
"src/scenario_engine/core/scenario_context.py"
"src/scenario_engine/core/scenario_timeline.py"
"src/scenario_engine/core/overlay_log.py"
"src/scenario_engine/core/causal_trace.py"
)

for f in "${FILES[@]}"; do
    if [[ -f "$f" ]]; then
        {
            echo "===================================================================="
            echo "FILE: $f"
            echo "===================================================================="
            cat "$f"
            echo
            echo
        } >> "$OUT"
    else
        {
            echo "===================================================================="
            echo "FILE: $f"
            echo "MISSING"
            echo
        } >> "$OUT"
    fi
done

echo "Dump written to $OUT"
