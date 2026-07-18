#!/usr/bin/env bash
set -e

OUT="scenario_engine_export_dump.txt"
> "$OUT"

FILES=(
"src/scenario_engine/export/manifest_builder.py"
"src/scenario_engine/export/scenario_exporter.py"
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
