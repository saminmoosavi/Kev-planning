"""Audit saved artifacts: python3 -m tests.audit_dataset DATASET_DIRECTORY.

Checks integrity and plan validity; exact labels are certified during generation.
"""
import json
from pathlib import Path
import sys
from collections import Counter
from planning_dataset import blocks
from planning_dataset.model import trajectory


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    expected = {t['problem_id'] for t in manifest['tasks']}
    ids, specifications = set(), set()
    sizes, splits, sources = Counter(), Counter(), Counter()
    total = 0
    for split in ('train', 'validation', 'test'):
        with (root / (split + '.jsonl')).open() as stream:
            for line in stream:
                r = json.loads(line)
                pid = r['problem_id']
                assert pid in expected and pid not in ids, pid
                ids.add(pid)
                spec = (tuple(r['objects']), tuple(r['initial_state']), tuple(r['goal_predicates']))
                assert spec not in specifications, pid
                specifications.add(spec)
                assert r == json.loads((root / 'records' / (pid + '.json')).read_text())
                objects = r['objects']
                initial, goal = frozenset(r['initial_state']), frozenset(r['goal_predicates'])
                plan = json.loads((root / 'plans' / (pid + '.json')).read_text())
                states = trajectory(initial, plan['actions'], blocks.actions(objects))
                assert goal <= states[-1]
                assert len(plan['actions']) == plan['cost'] == r['optimal_cost']
                samples = r['sampled_states']
                assert 0 < len(samples) <= 50
                assert len({tuple(s['predicates']) for s in samples}) == len(samples)
                for sample in samples:
                    state = frozenset(sample['predicates'])
                    cost = sample['optimal_cost_to_go']
                    assert blocks.valid(state, objects)
                    assert isinstance(cost, int) and cost >= 0
                    assert (cost == 0) == (goal <= state)
                    sources.update(sample['sources'])
                total += len(samples)
                splits[split] += 1
                sizes[len(objects)] += 1
    assert ids == expected, 'Incomplete dataset'
    return dict(problems=len(ids), sampled_states=total, blocks=dict(sizes),
                splits=dict(splits), source_memberships=dict(sources))

if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
