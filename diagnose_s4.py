import pandas as pd
import glob
from pathlib import Path
from collections import defaultdict

results = []

for path in glob.glob('data/training_datasets/*v2.2*/canonical.parquet'):
    df = pd.read_parquet(path)
    s4 = df[df['stage'] == 'S4']
    
    dataset_name = Path(path).parent.name
    parts = dataset_name.split('_')
    scenario = parts[0]
    severity = parts[1] if len(parts) > 1 else 'unknown'
    
    # Find which rule triggered S4
    rules = {}
    if 'triggered_rules' in s4.columns:
        for rule_list in s4['triggered_rules'].dropna():
            if isinstance(rule_list, (list, tuple)):
                for r in rule_list:
                    rules[r] = rules.get(r, 0) + 1
            elif isinstance(rule_list, str):
                rules[rule_list] = rules.get(rule_list, 0) + 1
    
    # Find features at S4 slots
    features = {}
    for col in ['consecutive_empty', 'empty_slot_rate', 'vote_count', 'vote_hash_diversity', 'validator_participation']:
        if col in s4.columns:
            features[col] = float(s4[col].mean())
    
    results.append({
        'dataset': dataset_name,
        'scenario': scenario,
        'severity': severity,
        's4_count': len(s4),
        's4_pct': round(len(s4)/len(df)*100, 2),
        'rules': rules,
        'features': features
    })

# Print ALL details sorted by S4 count
print('='*90)
print('FULL S4 DIAGNOSTIC REPORT - Per Dataset')
print('='*90)
for r in sorted(results, key=lambda x: x['s4_count'], reverse=True):
    print(f"\n{r['dataset']}")
    print(f"  Scenario: {r['scenario']} | Severity: {r['severity']}")
    print(f"  S4 Count: {r['s4_count']} slots ({r['s4_pct']}% of 10,000)")
    print(f"  Rules: {r['rules']}")
    print(f"  Features: {r['features']}")
    print('-'*80)

# Summary by scenario
print('\n' + '='*90)
print('SUMMARY BY SCENARIO')
print('='*90)
by_scenario = defaultdict(lambda: {'count': 0, 's4_total': 0})
for r in results:
    by_scenario[r['scenario']]['count'] += 1
    by_scenario[r['scenario']]['s4_total'] += r['s4_count']

for sc, data in sorted(by_scenario.items(), key=lambda x: x[1]['s4_total'], reverse=True):
    avg_s4 = data['s4_total'] / data['count']
    print(f"{sc:20s}: {data['s4_total']:5d} total S4 | {data['count']} datasets | avg {avg_s4:6.0f}/dataset")

# Check if S4 is identical across severities (bug indicator)
print('\n' + '='*90)
print('BUG CHECK: Is S4 count identical across severities?')
print('='*90)
for sc in by_scenario.keys():
    sc_datasets = [r for r in results if r['scenario'] == sc]
    s4_counts = [r['s4_count'] for r in sc_datasets]
    if len(set(s4_counts)) == 1:
        print(f"{sc:20s}: IDENTICAL S4 counts = {s4_counts[0]} across all severities -> POSSIBLE BUG")
    else:
        print(f"{sc:20s}: VARIED S4 counts = {s4_counts} -> likely correct behavior")
