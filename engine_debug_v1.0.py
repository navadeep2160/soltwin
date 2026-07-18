#!/usr/bin/env python3
"""
Engine Debug Script v1.0
Traces exactly why consecutive_empty increments for vote_delay scenarios.
"""

import pandas as pd
import glob
from pathlib import Path
from collections import defaultdict

def debug_engine_logic(l0_path, canonical_path, sample_slots=None):
    """Trace the exact engine decision path for given slots."""
    l0_df = pd.read_parquet(l0_path)
    can_df = pd.read_parquet(canonical_path)

    if sample_slots is None:
        sample_slots = can_df[can_df['consecutive_empty'] > 0]['slot'].head(20).tolist()

    print("="*90)
    print("ENGINE DEBUG TRACE")
    print("="*90)

    for slot in sample_slots:
        l0_row = l0_df[l0_df['slot'] == slot].iloc[0]
        can_row = can_df[can_df['slot'] == slot].iloc[0]

        blockhash = l0_row['blockhash']
        block_known = l0_row['block_known']
        is_empty_l0 = l0_row['is_empty']

        is_empty_engine = (blockhash is None) or (blockhash == "")
        if_condition = block_known or (blockhash is None)

        print(f"\nSlot {slot}:")
        print(f"  blockhash: {repr(blockhash)} (type: {type(blockhash).__name__})")
        print(f"  block_known: {block_known} (type: {type(block_known).__name__})")
        print(f"  is_empty (L0): {is_empty_l0}")
        print(f"  is_empty (engine line 115): {is_empty_engine}")
        print(f"  if condition (line 118): {if_condition}")
        print(f"  consecutive_empty (canonical): {can_row['consecutive_empty']}")
        print(f"  stage (canonical): {can_row['stage']}")

        if if_condition:
            print(f"  -> SHOULD enter IF branch (compute_consecutive_empty)")
        else:
            print(f"  -> SHOULD enter ELSE branch (read old counter)")

        if pd.isna(blockhash) and not block_known:
            print(f"  ⚠️  WARNING: blockhash=NaN, block_known=False")
            print(f"     bool(NaN) = {bool(float('nan'))} (TRUTHY!)")
            print(f"     'False or NaN' evaluates to NaN, which is truthy")

def run_full_diagnostic():
    """Run full diagnostic on all datasets."""
    print("="*90)
    print("FULL S4 DIAGNOSTIC (Post-Fix Verification)")
    print("="*90)

    results = []
    for path in glob.glob('data/training_datasets/*v2.2*/canonical.parquet'):
        df = pd.read_parquet(path)
        s4 = df[df['stage'] == 'S4']
        dataset_name = Path(path).parent.name
        parts = dataset_name.split('_')
        scenario = parts[0]
        severity = parts[1] if len(parts) > 1 else 'unknown'
        results.append({'dataset': dataset_name, 'scenario': scenario, 'severity': severity,
                       's4_count': len(s4), 's4_pct': round(len(s4)/len(df)*100, 2)})

    for r in sorted(results, key=lambda x: x['s4_count'], reverse=True):
        print(f"\n{r['dataset']}: S4 = {r['s4_count']} ({r['s4_pct']}%)")

    print("\n" + "="*90)
    print("BUG CHECK: Identical S4 across severities?")
    print("="*90)
    by_scenario = defaultdict(list)
    for r in results: by_scenario[r['scenario']].append(r['s4_count'])
    for sc, counts in by_scenario.items():
        if len(set(counts)) == 1 and len(counts) == 3:
            print(f"{sc:20s}: IDENTICAL {counts[0]} -> BUG STILL PRESENT")
        else:
            print(f"{sc:20s}: VARIED {counts} -> CORRECT")

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'debug':
        debug_engine_logic(
            'data/training_datasets/vote_delay_mild_v2.2_10k_20260717_060722/l0_records.parquet',
            'data/training_datasets/vote_delay_mild_v2.2_10k_20260717_060722/canonical.parquet'
        )
    else:
        run_full_diagnostic()