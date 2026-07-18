#!/usr/bin/env bash
set -e

OUT="scenario_engine_reports_dump.txt"
> "$OUT"

FILES=(
src/scenario_engine/reports/dataset_report.py
src/scenario_engine/reports/quality_report.py
src/scenario_engine/reports/research_report.py
src/scenario_engine/reports/scenario_report.py
)

for f in "${FILES[@]}"; do
    echo "============================================================" >> "$OUT"
    echo "FILE: $f" >> "$OUT"
    echo "============================================================" >> "$OUT"

    if [ -f "$f" ]; then
        cat "$f" >> "$OUT"
    else
        echo "[FILE NOT FOUND]" >> "$OUT"
    fi

    echo "" >> "$OUT"
    echo "" >> "$OUT"
done

echo "Dump written to $OUT"
