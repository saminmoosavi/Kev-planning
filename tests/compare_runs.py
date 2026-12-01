"""Compare all sampled labels from two real runs: python3 tests/compare_runs.py A B."""
import json
from pathlib import Path
import sys

def records(root):
    return {p.stem: json.loads(p.read_text()) for p in (Path(root) / 'records').glob('*.json')}

a, b = map(records, sys.argv[1:])
assert a.keys() == b.keys() and a
count = 0
for pid in a:
    for key in ('initial_state', 'goal_predicates', 'optimal_cost', 'problem_pddl'):
        assert a[pid][key] == b[pid][key], (pid, key)
    labels = lambda r: {tuple(s['predicates']): s['optimal_cost_to_go'] for s in r['sampled_states']}
    assert labels(a[pid]) == labels(b[pid]), pid
    count += len(a[pid]['sampled_states'])
print(f'Exact agreement: {len(a)} problems, {count} sampled-state labels')
