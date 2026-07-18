#!/bin/bash
# run_27_v3.sh — Batch run all 27 scenarios (9 families × 3 severities)
# v3.0.0 — Uses pipeline_v3.py with temporal templates and Hybrid+ stage assignment
#
# Usage:
#   chmod +x run_27_v3.sh
#   ./run_27_v3.sh [healthy_dataset_path] [output_dir]
#
# Example:
#   ./run_27_v3.sh data/training_datasets/healthy_v2.0_10k data/training_datasets

set -euo pipefail

HEALTHY_DATASET="${1:-data/training_datasets/healthy_v2.0_10k}"
OUTPUT_DIR="${2:-data/training_datasets}"
CONFIG_DIR="src/scenario_engine/scenarios"
BASELINE_DIR="data/baselines/baseline_v1.0_10k_test"
SEED_BASE=42

# Timestamp for this batch run
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BATCH_ID="v3_batch_${TIMESTAMP}"

# Create batch log directory
LOG_DIR="data/batch_logs/${BATCH_ID}"
mkdir -p "${LOG_DIR}"

echo "========================================"
echo "SolTwin Scenario Engine v3.0 — 27-Run Batch"
echo "========================================"
echo "Batch ID: ${BATCH_ID}"
echo "Healthy:  ${HEALTHY_DATASET}"
echo "Output:   ${OUTPUT_DIR}"
echo "Log dir:  ${LOG_DIR}"
echo "Started:  $(date)"
echo "========================================"

# Scenario families and their temporal templates
SCENARIOS=(
    "vote_delay"
    "leader_failure"
    "validator_availability"
    "transaction_congestion"
    "fork_persistence"
    "mass_dropout"
    "consensus_stall"
    "network_partition"
)

SEVERITIES=("mild" "moderate" "severe")

TOTAL=0
PASSED=0
FAILED=0
REVIEW=0
REJECTED=0

RESULTS_FILE="${LOG_DIR}/batch_results.jsonl"
SUMMARY_FILE="${LOG_DIR}/batch_summary.json"

echo "[]" > "${SUMMARY_FILE}"

run_scenario() {
    local scenario="$1"
    local severity="$2"
    local seed="$3"
    local dataset_id="${scenario}_${severity}_v3.0_${TIMESTAMP}"
    local log_file="${LOG_DIR}/${scenario}_${severity}.log"

    echo ""
    echo "[$(date +%H:%M:%S)] Running: ${scenario} / ${severity}"
    echo "  Dataset ID: ${dataset_id}"
    echo "  Log: ${log_file}"

    local start_time
    start_time=$(date +%s)

    if PYTHONPATH=~/solana/src uv run python pipeline_v3.py \
        --scenario "${scenario}" \
        --severity "${severity}" \
        --dataset-id "${dataset_id}" \
        --healthy-dataset "${HEALTHY_DATASET}" \
        --output-dir "${OUTPUT_DIR}" \
        --config-dir "${CONFIG_DIR}" \
        --baseline-dir "${BASELINE_DIR}" \
        --seed "${seed}" \
        2>&1 | tee "${log_file}"; then

        local end_time
        end_time=$(date +%s)
        local duration=$((end_time - start_time))

        # Extract result from log
        local result_line
        result_line=$(tail -n 20 "${log_file}" | grep -o '"recommendation": "[^"]*"' | head -1)
        local recommendation="UNKNOWN"
        if [[ "${result_line}" == *"EXPORT"* ]]; then
            recommendation="EXPORT"
            ((PASSED++))
        elif [[ "${result_line}" == *"REVIEW"* ]]; then
            recommendation="REVIEW"
            ((REVIEW++))
        else
            recommendation="REJECT"
            ((REJECTED++))
        fi

        echo "  Result: ${recommendation} (${duration}s)"

        # Write result to JSONL
        echo "{"scenario":"${scenario}","severity":"${severity}","dataset_id":"${dataset_id}","recommendation":"${recommendation}","duration_s":${duration},"timestamp":"$(date -Iseconds)"}" >> "${RESULTS_FILE}"

        ((TOTAL++))
        return 0
    else
        echo "  FAILED (exit code $?)"
        echo "{"scenario":"${scenario}","severity":"${severity}","dataset_id":"${dataset_id}","recommendation":"FAILED","duration_s":0,"timestamp":"$(date -Iseconds)"}" >> "${RESULTS_FILE}"
        ((TOTAL++))
        ((FAILED++))
        return 1
    fi
}

# Run all 27 scenarios
for scenario in "${SCENARIOS[@]}"; do
    for severity in "${SEVERITIES[@]}"; do
        seed=$((SEED_BASE + TOTAL))
        run_scenario "${scenario}" "${severity}" "${seed}" || true
    done
done

# Generate summary
echo ""
echo "========================================"
echo "BATCH COMPLETE: ${BATCH_ID}"
echo "========================================"
echo "Total:     ${TOTAL}/27"
echo "EXPORT:    ${PASSED}"
echo "REVIEW:    ${REVIEW}"
echo "REJECT:    ${REJECTED}"
echo "FAILED:    ${FAILED}"
echo "Duration:  $(($(date +%s) - $(date -d "${TIMESTAMP}" +%s 2>/dev/null || echo 0)))s"
echo "Ended:     $(date)"
echo "========================================"

# Write summary JSON
cat > "${SUMMARY_FILE}" <<EOF
{
  "batch_id": "${BATCH_ID}",
  "timestamp": "$(date -Iseconds)",
  "total_scenarios": ${TOTAL},
  "export": ${PASSED},
  "review": ${REVIEW},
  "reject": ${REJECTED},
  "failed": ${FAILED},
  "healthy_dataset": "${HEALTHY_DATASET}",
  "output_dir": "${OUTPUT_DIR}",
  "results_file": "${RESULTS_FILE}",
  "pass_rate": $(( TOTAL > 0 ? (PASSED * 100 / TOTAL) : 0 )).0
}
EOF

echo "Summary: ${SUMMARY_FILE}"
echo "Results: ${RESULTS_FILE}"

# Exit with error if any failed
if [[ ${FAILED} -gt 0 ]]; then
    echo "WARNING: ${FAILED} scenarios failed"
    exit 1
fi

exit 0