#!/usr/bin/env python3
"""SolTwin Batch Dataset Generator v2.2 — Live output + log file"""

import subprocess
import sys
import os
import time
import json
import re
from datetime import datetime
from pathlib import Path

SCENARIOS = [
    "vote_delay", "leader_failure", "fork_persistence",
    "participation_loss", "transaction_congestion", "validator_availability",
    "consensus_stall", "network_partition", "mass_dropout",
]
SEVERITIES = ["mild", "moderate", "severe"]

PYTHON = sys.executable
PIPELINE = "scenario_engine_pipeline.py"
LOG_FILE = "dataset.log"


def log_both(msg, fh, term=True):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    fh.write(line + "\n")
    fh.flush()
    if term:
        print(line)


def extract_stages(stdout):
    for line in stdout.split("\n"):
        if "Stages:" in line and "{" in line:
            try:
                return json.loads(line.split("Stages:")[1].strip().replace("'", '"'))
            except:
                pass
    return {}


def extract_yaml(stdout):
    checks = []
    for line in stdout.split("\n"):
        m = re.search(r'  ([\w_]+): ([\d.]+) -> ([\d.]+) \(([+-]?[\d.]+)%\) -- (PASSED|FAILED)', line)
        if m:
            checks.append({
                "f": m.group(1), "o": float(m.group(2)),
                "m": float(m.group(3)), "p": float(m.group(4)), "s": m.group(5)
            })
    return checks


def run(scenario, severity, dataset_id, fh):
    cmd = [PYTHON, PIPELINE, "--scenario", scenario, "--severity", severity, "--dataset-id", dataset_id]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.expanduser("~/solana/src")
    log_both(f"\n{'='*70}", fh)
    log_both(f"  RUNNING: {scenario} | {severity}", fh)
    log_both(f"  Dataset ID: {dataset_id}", fh)
    log_both(f"{'='*70}", fh)
    result = subprocess.run(cmd, env=env, cwd=os.path.expanduser("~/solana"), capture_output=True, text=True)
    fh.write(result.stdout)
    fh.write(result.stderr)
    fh.flush()
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    stages = extract_stages(result.stdout)
    yaml_ok = "YAML change verification: PASSED" in result.stdout
    success = result.returncode == 0 and yaml_ok
    checks = extract_yaml(result.stdout)
    log_both(f"  {'SUCCESS' if success else 'FAILED'}", fh)
    if stages:
        log_both(f"  Stages: {stages}", fh)
    if checks:
        log_both("  Before/After:", fh)
        for c in checks:
            log_both(f"    {c['f']}: {c['o']:.4f} -> {c['m']:.4f} ({c['p']:+.1f}%) -- {c['s']}", fh)
    return success, stages, checks


def main():
    total = len(SCENARIOS) * len(SEVERITIES)
    ok = 0
    fail = []
    results = []
    t0 = time.time()
    log_path = Path.home() / "solana" / LOG_FILE
    with open(log_path, "w") as fh:
        log_both("="*70, fh)
        log_both("  SOLTWIN BATCH DATASET GENERATOR v2.2", fh)
        log_both(f"  Total: {total} runs", fh)
        log_both(f"  Log: {log_path}", fh)
        log_both("="*70, fh)
        for i, sc in enumerate(SCENARIOS, 1):
            for j, se in enumerate(SEVERITIES, 1):
                n = (i-1)*len(SEVERITIES) + j
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                ds = f"{sc}_{se}_v2.2_10k_{ts}"
                elapsed = time.time() - t0
                avg = elapsed / max(n-1, 1) if n > 1 else 226
                eta = (total - n + 1) * avg / 60
                log_both(f"\n[{n}/{total}] {sc} | {se} | ETA: {eta:.0f}min", fh)
                success, stages, checks = run(sc, se, ds, fh)
                results.append({"sc": sc, "se": se, "ok": success, "st": stages, "ch": checks})
                if success:
                    ok += 1
                else:
                    fail.append((sc, se, ds))
        elapsed = time.time() - t0
        log_both("\n" + "="*70, fh)
        log_both("  BATCH COMPLETE", fh)
        log_both(f"  Success: {ok}/{total} | Failed: {len(fail)}", fh)
        log_both(f"  Time: {elapsed:.0f}s ({elapsed/60:.1f}min)", fh)
        log_both("\n  STAGE SUMMARY:", fh)
        log_both(f"  {'Scenario':<25} {'Sev':<6} {'S0':>6} {'S1':>6} {'S2':>6} {'S3':>6} {'S4':>6} {'Tot':>6}", fh)
        log_both("  " + "-"*65, fh)
        for r in results:
            if r["ok"]:
                s = r["st"]
                tot = sum(s.values())
                log_both(f"  {r['sc']:<25} {r['se']:<6} {s.get('S0',0):>6} {s.get('S1',0):>6} {s.get('S2',0):>6} {s.get('S3',0):>6} {s.get('S4',0):>6} {tot:>6}", fh)
        if fail:
            log_both("\n  FAILED:", fh)
            for f in fail:
                log_both(f"    {f[0]} | {f[1]} | {f[2]}", fh)
        log_both(f"\n  Log saved: {log_path}", fh)
    print(f"\n{'='*70}")
    print(f"  DONE! Log: {log_path}")
    print(f"  View: cat {log_path}")
    print(f"{'='*70}")
    return len(fail) == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)