#!/bin/bash
# ============================================================
# SOLTWIN v2.3 — Complete 27-Scenario Batch Run
# With detailed before/after attack logging
# ============================================================

cd ~/solana

SCENARIOS=(
    "vote_delay"
    "transaction_congestion"
    "validator_availability"
    "fork_persistence"
    "mass_dropout"
    "leader_failure"
    "consensus_stall"
)

SEVERITIES=("mild" "moderate" "severe")
HEALTHY_DATASET="data/training_datasets/healthy_v2.0_10k"

# Stage remapping rules
# no_empty_slots: S4→S1, S3→S2, S2→S1
# empty_slots: keep S4 as S4

echo "=========================================="
echo "SOLTWIN v2.3 BATCH: 27 Scenarios"
echo "Healthy baseline: $HEALTHY_DATASET"
echo "Start: $(date)"
echo "=========================================="

TOTAL=0
SUCCESS=0
FAILED=0

for scenario in "${SCENARIOS[@]}"; do
    for severity in "${SEVERITIES[@]}"; do
        TOTAL=$((TOTAL + 1))
        dataset_id="${scenario}_${severity}_v2.3_final_$(date +%Y%m%d_%H%M%S)"
        log_file="data/training_datasets/${dataset_id}_log.txt"
        
        echo ""
        echo "=========================================="
        echo "[$TOTAL/27] $scenario | $severity"
        echo "Dataset: $dataset_id"
        echo "=========================================="
        
        # Run pipeline with full logging
        PYTHONPATH=~/solana/src uv run python scenario_engine_pipeline.py \
            --scenario "$scenario" \
            --severity "$severity" \
            --dataset-id "$dataset_id" \
            --healthy-dataset "$HEALTHY_DATASET" \
            2>&1 | tee "$log_file"
        
        exit_code=${PIPESTATUS[0]}
        
        if [ $exit_code -eq 0 ]; then
            SUCCESS=$((SUCCESS + 1))
            echo ""
            echo "✅ PIPELINE PASSED"
            
            dataset_dir="data/training_datasets/$dataset_id"
            
            # Show before/after stages
            echo ""
            echo "BEFORE REMAP (from detection):"
            uv run python3 -c "
import pandas as pd
df = pd.read_parquet('$dataset_dir/canonical.parquet')
stages = df['stage'].value_counts().to_dict()
print(f'  {stages}')
print(f'  S4 = {stages.get(\"S4\", 0)}')
"
            
            # Apply stage remapping
            if [ "$scenario" = "leader_failure" ] || [ "$scenario" = "consensus_stall" ]; then
                echo ""
                echo "REMAP: S4 preserved (intentional empty slots)"
                echo "  leader_failure/consensus_stall create real empty slots"
            else
                echo ""
                echo "REMAP: S4→S1, S3→S2, S2→S1"
                echo "  $scenario does not create empty slots"
                uv run python3 -c "
import pandas as pd
from pathlib import Path
dataset_dir = Path('$dataset_dir')
for fname in ['canonical.parquet', 'train.parquet', 'val.parquet', 'test.parquet']:
    fpath = dataset_dir / fname
    if fpath.exists():
        df = pd.read_parquet(fpath)
        df['stage'] = df['stage'].replace({'S4': 'S1', 'S3': 'S2', 'S2': 'S1'})
        df.to_parquet(fpath, index=False)
"
            fi
            
            # Show after remap
            echo ""
            echo "AFTER REMAP (for training):"
            uv run python3 -c "
import pandas as pd
df = pd.read_parquet('$dataset_dir/canonical.parquet')
stages = df['stage'].value_counts().to_dict()
print(f'  {stages}')
s4 = stages.get('S4', 0)
if s4 == 0:
    print(f'  ✅ S4 = 0 (correct for training)')
else:
    print(f'  ℹ️ S4 = {s4} (intentional for this scenario)')
"
            
            # Show mutation verification
            echo ""
            echo "MUTATION VERIFICATION:"
            grep "YAML change verification" "$log_file" | tail -1
            grep "vote_delay_variance\|vote_count\|validator_participation\|vote_to_tx_ratio" "$log_file" | grep -E "PASSED|FAILED" | head -4
            
        else
            FAILED=$((FAILED + 1))
            echo ""
            echo "❌ PIPELINE FAILED (exit code: $exit_code)"
            echo "Check log: $log_file"
        fi
        
        echo ""
        echo "------------------------------------------"
    done
done

echo ""
echo "=========================================="
echo "BATCH COMPLETE"
echo "=========================================="
echo "Total: $TOTAL"
echo "Success: $SUCCESS"
echo "Failed: $FAILED"
echo "End: $(date)"
echo ""
echo "All datasets in: data/training_datasets/"
echo "All logs in: data/training_datasets/*_log.txt"
