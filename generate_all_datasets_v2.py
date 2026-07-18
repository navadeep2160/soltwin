#!/usr/bin/env python3
"""
SolTwin Batch Dataset Generator v2.1
- Timestamped unique IDs (no conflicts)
- Full logging to file + terminal
- Clear before/after evidence summary
- Progress tracking with ETA
"""

import subprocess
import sys
import os
import time
import json
from datetime import datetime
from pathlib import Path


SCENARIOS = [
    "vote_delay", "leader_failure", "fork_persistence",
    "participation_loss", "transaction_congestion", "validator_availability",
    "consensus_stall", "network_partition", "mass_dropout",
]
SEVERITIES = ["mild", "moderate", "severe"]

PYTHON = sys.executable
PIPELINE_SCRIPT = "scenario_engine_pipeline.py"
LOG_FILE = f"batch_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


def log_both(msg, log_fh, terminal=True):
    """Write to both log file and terminal."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    log_fh.write(line + "\n")
    log_fh.flush()
    if terminal:
        print(line)


def run_pipeline(scenario: str, severity: str, dataset_id: str, log_fh) -> tuple:
    """Run single pipeline and capture key results."""
    cmd = [
        PYTHON, PIPELINE_SCRIPT,
        "--scenario", scenario,
        "--severity", severity,
        "--dataset-id", dataset_id,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.expanduser("~/solana/src")

    log_both(f"\n{'='*70}", log_fh)
    log_both(f"  RUNNING: {scenario} | {severity}", log_fh)
    log_both(f"  Dataset ID: {dataset_id}", log_fh)
    log_both(f"{'='*70}", log_fh)

    # Run pipeline and capture output for parsing
    result = subprocess.run(
        cmd, env=env,
        cwd=os.path.expanduser("~/solana"),
        capture_output=True,
        text=True,
    )

    # Write full output to log
    log_fh.write(result.stdout)
    log_fh.write(result.stderr)
    log_fh.flush()

    # Parse key results from output
    stages = {}
    yaml_passed = False
    yaml_checks = []
    total_time = 0

    for line in result.stdout.split("\n"):
        if "Stages:" in line and "{" in line:
            try:
                stages_str = line.split("Stages:")[1].strip()
                stages = json.loads(stages_str.replace("'", '"'))
            except:
                pass
        if "YAML change verification: PASSED" in line:
            yaml_passed = True
        if "YAML change verification: FAILED" in line:
            yaml_passed = False
        if "consecutive_empty:" in line and "PASSED" in line:
            yaml_checks.append("consecutive_empty: PASSED")
        if "empty_slot_rate:" in line and "PASSED" in line:
            yaml_checks.append("empty_slot_rate: PASSED")
        if "vote_count:" in line and "PASSED" in line:
            yaml_checks.append("vote_count: PASSED")
        if "Time:" in line and "|" in line:
            try:
                time_str = line.split("Time:")[1].split("|")[0].strip()
                total_time = float(time_str.replace("s", ""))
            except:
                pass

    success = result.returncode == 0 and yaml_passed

    # Print summary to terminal
    if success:
        log_both(f"  ✅ SUCCESS", log_fh)
        log_both(f"  Stages: {stages}", log_fh)
        log_both(f"  YAML checks: {yaml_checks}", log_fh)
    else:
        log_both(f"  ❌ FAILED (exit={result.returncode}, yaml={yaml_passed})", log_fh)
        if not yaml_passed:
            log_both(f"  YAML checks failed: {yaml_checks}", log_fh)

    return success, stages, total_time


def main():
    total = len(SCENARIOS) * len(SEVERITIES)
    successes = 0
    failures = []
    results = []
    start_time = time.time()

    # Open log file
    log_path = Path.home() / "solana" / LOG_FILE
    with open(log_path, "w") as log_fh:

        log_both("="*70, log_fh)
        log_both("  SOLTWIN BATCH DATASET GENERATOR v2.1", log_fh)
        log_both(f"  Scenarios: {len(SCENARIOS)} | Severities: {len(SEVERITIES)} | Total: {total}", log_fh)
        log_both(f"  Log file: {log_path}", log_fh)
        log_both("="*70, log_fh)

        for i, scenario in enumerate(SCENARIOS, 1):
            for j, severity in enumerate(SEVERITIES, 1):
                run_num = (i - 1) * len(SEVERITIES) + j
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dataset_id = f"{scenario}_{severity}_v2.1_10k_{timestamp}"

                # Progress with ETA
                elapsed = time.time() - start_time
                avg_time = elapsed / max(run_num - 1, 1)
                remaining = (total - run_num + 1) * avg_time
                eta = datetime.now().timestamp() + remaining
                eta_str = datetime.fromtimestamp(eta).strftime("%H:%M:%S")

                log_both(f"\n[{run_num}/{total}] {scenario} | {severity} | ETA: {eta_str}", log_fh)

                success, stages, run_time = run_pipeline(scenario, severity, dataset_id, log_fh)

                results.append({
                    "scenario": scenario,
                    "severity": severity,
                    "dataset_id": dataset_id,
                    "success": success,
                    "stages": stages,
                    "time": run_time,
                })

                if success:
                    successes += 1
                else:
                    failures.append((scenario, severity, dataset_id))

        # Final summary
        elapsed = time.time() - start_time

        log_both("\n" + "="*70, log_fh)
        log_both("  BATCH COMPLETE", log_fh)
        log_both("="*70, log_fh)
        log_both(f"  Total: {total} | Success: {successes} | Failed: {len(failures)}", log_fh)
        log_both(f"  Time: {elapsed:.0f}s ({elapsed/60:.1f} min)", log_fh)
        log_both(f"  Avg per run: {elapsed/total:.0f}s", log_fh)
        log_both(f"  Log saved: {log_path}", log_fh)

        # Stage distribution summary
        log_both("\n  STAGE DISTRIBUTION SUMMARY:", log_fh)
        for r in results:
            if r["success"]:
                stages = r["stages"]
                s4 = stages.get("S4", 0)
                s3 = stages.get("S3", 0)
                s2 = stages.get("S2", 0)
                s1 = stages.get("S1", 0)
                s0 = stages.get("S0", 0)
                log_both(f"  {r['scenario'][:20]:20} {r['severity']:8} | S0:{s0:5} S1:{s1:5} S2:{s2:5} S3:{s3:5} S4:{s4:5}", log_fh)

        if failures:
            log_both("\n  FAILED RUNS:", log_fh)
            for s, se, d in failures:
                log_both(f"    - {s} | {se} | {d}", log_fh)

    # Also print final summary to terminal
    print(f"\n{'='*70}")
    print(f"  Log file saved: {log_path}")
    print(f"  View with: cat {log_path}")
    print(f"  Or: tail -f {log_path}")
    print(f"{'='*70}")

    return len(failures) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)