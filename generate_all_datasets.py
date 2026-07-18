#!/usr/bin/env python3
"""
SolTwin Scenario Engine -- Batch Dataset Generator (Python)
Generates all 18 datasets: 6 scenarios x 3 severities
Shows LIVE output. Each dataset has a unique timestamp so nothing is ever overwritten.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

SCENARIOS = [
    "vote_delay",
    "leader_failure",
    "fork_persistence",
    "participation_loss",
    "transaction_congestion",
    "validator_availability",
]

SEVERITIES = ["mild", "moderate", "severe"]

def run_scenario(scenario: str, severity: str, seed: int = 42) -> dict:
    """Run a single scenario and return results."""
    # Unique timestamped ID: e.g. vote_delay_moderate_v1.0_10k_20260716_193045
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_id = f"{scenario}_{severity}_v1.0_10k_{timestamp}"

    cmd = [
        "python", "scenario_engine_pipeline.py",
        "--scenario", scenario,
        "--severity", severity,
        "--dataset-id", dataset_id,
        "--seed", str(seed),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.home() / "solana" / "src")

    start = time.perf_counter()

    result = subprocess.run(
        cmd,
        cwd=Path.home() / "solana",
        env=env,
    )

    elapsed = time.perf_counter() - start

    return {
        "scenario": scenario,
        "severity": severity,
        "dataset_id": dataset_id,
        "success": result.returncode == 0,
        "elapsed": elapsed,
    }

def main():
    print("=" * 70)
    print("SOLTWIN BATCH DATASET GENERATOR")
    print("=" * 70)
    print(f"Scenarios: {len(SCENARIOS)} | Severities: {len(SEVERITIES)} | Total: {len(SCENARIOS) * len(SEVERITIES)}")
    print("Naming: {scenario}_{severity}_v1.0_10k_YYYYMMDD_HHMMSS (unique per run)")
    print("=" * 70)

    results = []
    total_start = time.perf_counter()

    for i, scenario in enumerate(SCENARIOS, 1):
        for j, severity in enumerate(SEVERITIES, 1):
            run_num = (i - 1) * len(SEVERITIES) + j
            print(f"\n[{run_num}/18] Running: {scenario} | {severity}")
            print("-" * 70)

            result = run_scenario(scenario, severity)
            results.append(result)

            status = "SUCCESS" if result["success"] else "FAILED"
            print(f"\n{status}: {result['dataset_id']} ({result['elapsed']:.1f}s)")
            print("=" * 70)

    total_elapsed = time.perf_counter() - total_start
    success_count = sum(1 for r in results if r["success"])
    failed_count = len(results) - success_count

    print("\n" + "=" * 70)
    print("BATCH COMPLETE")
    print("=" * 70)
    print(f"Total:    {len(results)}")
    print(f"Success:  {success_count}")
    print(f"Failed:   {failed_count}")
    print(f"Time:     {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print("=" * 70)

    if failed_count > 0:
        print("\nFailed runs:")
        for r in results:
            if not r["success"]:
                print(f"  FAIL {r['dataset_id']}")

    # List all generated datasets
    print("\nGenerated datasets:")
    datasets_dir = Path.home() / "solana" / "data" / "training_datasets"
    for r in results:
        if r["success"]:
            ds_path = datasets_dir / r["dataset_id"]
            if ds_path.exists():
                print(f"  {r['dataset_id']}")

    return 0 if failed_count == 0 else 1

if __name__ == "__main__":
    sys.exit(main())