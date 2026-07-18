#!/usr/bin/env bash
set -e

OUT="scenario_engine_execution_dump.txt"
> "$OUT"

FILES=(
"src/scenario_engine/execution/execution___init__.py"
"src/scenario_engine/execution/l0_overlay.py"
"src/scenario_engine/execution/l0_reconstructor.py"
"src/scenario_engine/execution/protocol_invariant_checker.py"
"src/scenario_engine/execution/protocol_operations.py"
"src/scenario_engine/execution/scenario_scheduler.py"
"src/scenario_engine/execution/success_evaluator.py"
)

for f in "${FILES[@]}"; do
    {
        echo "======================================================================"
        echo "FILE: $f"
        echo "======================================================================"

        if [[ -f "$f" ]]; then
            cat "$f"
        else
            echo "ERROR: File not found."
        fi

        echo
        echo
    } >> "$OUT"
done

echo
echo "Dump complete."
echo "Output: $OUT"
echo "Files dumped: ${#FILES[@]}"
