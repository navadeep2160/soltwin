cat > dump_all_source.sh <<'EOF'
#!/usr/bin/env bash
set -e

OUT="soltwin_full_source_dump.txt"
> "$OUT"

find . \
    \( \
        -path "./.git" -o \
        -path "./.venv" -o \
        -path "./venv" -o \
        -path "./__pycache__" -o \
        -path "./.pytest_cache" -o \
        -path "./.mypy_cache" -o \
        -path "./node_modules" -o \
        -path "./store/checkpoints" -o \
        -path "./store/models" -o \
        -path "./store/raw" -o \
        -path "./store/processed" -o \
        -path "./store/logs" -o \
        -path "./store/experiments" -o \
        -path "./store/graphs" -o \
        -path "./data/training_datasets" -o \
        -path "./data/baselines" -o \
        -path "./data/validation_output" \
    \) -prune \
    -o \
    -type f \
    \( \
        -name "*.py" -o \
        -name "*.yaml" -o \
        -name "*.yml" -o \
        -name "*.json" -o \
        -name "*.toml" -o \
        -name "*.md" -o \
        -name "*.txt" -o \
        -name "*.sh" -o \
        -name "*.sql" -o \
        -name "*.cfg" -o \
        -name "*.ini" -o \
        -name "*.env" -o \
        -name "Dockerfile" -o \
        -name "*.dockerfile" \
    \) \
    | sort | while read file
do
    echo "==================================================" >> "$OUT"
    echo "FILE: ${file#./}" >> "$OUT"
    echo "==================================================" >> "$OUT"
    cat "$file" >> "$OUT"
    echo -e "\n\n" >> "$OUT"
done

echo "Done."
echo "Created: $OUT"
echo "Size:"
ls -lh "$OUT"
EOF

chmod +x dump_all_source.sh
./dump_all_source.sh