#!/usr/bin/env python3
import subprocess, sys, os, time, json, re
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

def run(scenario, severity, dataset_id, fh):
    cmd = [PYTHON, PIPELINE, "--scenario", scenario, "--severity", severity, "--dataset-id", dataset_id]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.expanduser("~/solana/src")
    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"\n{'='*70}\n[{ts}] RUNNING: {scenario} | {severity}\nDataset: {dataset_id}\n{'='*70}\n"
    print(header, end="")
    fh.write(header)
    fh.flush()
    
    # LIVE OUTPUT - no capture, tee to both terminal and file
    import select
    process = subprocess.Popen(cmd, env=env, cwd=os.path.expanduser("~/solana"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    output_lines = []
    for line in process.stdout:
        print(line, end="")
        fh.write(line)
        fh.flush()
        output_lines.append(line)
    
    process.wait()
    stdout = "".join(output_lines)
    
    # Parse results
    stages = {}
    for line in stdout.split("\n"):
        if "Stages:" in line and "{" in line:
            try:
                stages = json.loads(line.split("Stages:")[1].strip().replace("'", '"'))
            except:
                pass
    
    yaml_ok = "YAML change verification: PASSED" in stdout
    success = process.returncode == 0 and yaml_ok
    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    result = f"[{ts}] {'SUCCESS' if success else 'FAILED'}\nStages: {stages}\n{'='*70}\n"
    print(result, end="")
    fh.write(result)
    fh.flush()
    
    return success, stages

def main():
    total = len(SCENARIOS) * len(SEVERITIES)
    ok = 0
    fail = []
    t0 = time.time()
    
    log_path = Path.home() / "solana" / "dataset.log"
    
    with open(log_path, "w") as fh:
        fh.write(f"SOLTWIN BATCH - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n27 runs\n{'='*70}\n\n")
        fh.flush()
        
        for i, sc in enumerate(SCENARIOS, 1):
            for j, se in enumerate(SEVERITIES, 1):
                n = (i-1)*len(SEVERITIES) + j
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                ds = f"{sc}_{se}_v2.2_10k_{ts}"
                
                elapsed = time.time() - t0
                avg = elapsed / max(n-1, 1) if n > 1 else 226
                eta = (total - n + 1) * avg / 60
                
                eta_msg = f"\n[{n}/{total}] ETA: {eta:.0f}min | {sc} | {se}\n"
                print(eta_msg, end="")
                fh.write(eta_msg)
                fh.flush()
                
                success, stages = run(sc, se, ds, fh)
                if success:
                    ok += 1
                else:
                    fail.append((sc, se, ds))
        
        elapsed = time.time() - t0
        summary = f"\n{'='*70}\nBATCH COMPLETE\nSuccess: {ok}/{total} | Failed: {len(fail)}\nTime: {elapsed:.0f}s ({elapsed/60:.1f}min)\n{'='*70}\n"
        print(summary, end="")
        fh.write(summary)
        fh.flush()
        
        if fail:
            fh.write("\nFAILED:\n")
            for f in fail:
                fh.write(f"  {f[0]} | {f[1]}\n")
            fh.flush()
    
    print(f"\nLog: {log_path}")
    return len(fail) == 0

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
