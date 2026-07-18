#!/usr/bin/env bash
set -e

OUT="scenario_engine_scenarios_dump.txt"
rm -f "$OUT"

FILES=(
"src/scenario_engine/scenarios/base_scenario.yaml"
"src/scenario_engine/scenarios/severity_profiles.yaml"

"src/scenario_engine/scenarios/leader_failure.yaml"
"src/scenario_engine/scenarios/vote_delay.yaml"
"src/scenario_engine/scenarios/fork_persistence.yaml"
"src/scenario_engine/scenarios/participation_loss.yaml"
"src/scenario_engine/scenarios/transaction_congestion.yaml"
"src/scenario_engine/scenarios/validator_availability.yaml"

"src/scenario_engine/scenarios/research_leader_failure.yaml"
"src/scenario_engine/scenarios/research_vote_delay.yaml"
"src/scenario_engine/scenarios/research_fork_persistence.yaml"
"src/scenario_engine/scenarios/research_participation_loss.yaml"
"src/scenario_engine/scenarios/research_transaction_congestion.yaml"
"src/scenario_engine/scenarios/research_validator_availability.yaml"

"src/scenario_engine/scenarios/scenario_loader.py"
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
