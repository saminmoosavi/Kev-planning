"""Audit saved scalability plans and suffix labels without state-space enumeration."""
import argparse
import json
from pathlib import Path
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.pipeline import atomic_json


def audit(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    tasks = {t['problem_id']: t for t in manifest['tasks']}
    assert len(tasks) == len(manifest['tasks'])
    configurations = set()
    for task in tasks.values():
        initial, goal = frozenset(task['initial']), frozenset(task['goal'])
        assert blocks.valid(initial, task['objects']) and blocks.valid(goal, task['objects'])
        assert not goal <= initial
        assert task['changed_supports'] >= max(3, len(task['objects']) // 3)
        for state in (initial, goal):
            assert state not in configurations
            configurations.add(state)
    for n in (8, 10, 12, 15, 17):
        assert sum(len(t['objects']) == n for t in tasks.values()) == manifest['config']['per_size']
    records = {p.stem: json.loads(p.read_text()) for p in (out / 'records').glob('*.json')}
    attempts = {p.stem: json.loads(p.read_text()) for p in (out / 'attempts').glob('*.json')}
    labels = 0
    for pid, record in records.items():
        task, attempt = tasks[pid], attempts[pid]
        assert attempt['status'] == 'solved' and attempt['returncode'] == 0 and not attempt['timeout']
        assert '--search astar(lmcut())' in attempt['command']
        assert f"--overall-memory-limit {manifest['config']['memory_mib']}M" in attempt['command']
        assert f"--overall-time-limit {manifest['config']['timeout']}s" in attempt['command']
        plan = json.loads((out / 'plans' / (pid + '.json')).read_text())
        states = trajectory(frozenset(task['initial']), plan['actions'], blocks.actions(task['objects']))
        assert len(states) == len(set(states))
        assert frozenset(task['goal']) <= states[-1]
        assert all(blocks.valid(state, task['objects']) for state in states)
        assert record['optimal_cost'] == plan['cost'] == len(states) - 1 == attempt['verified_plan_length']
        assert record['initial_state'] == task['initial'] and record['goal_predicates'] == task['goal']
        assert record['domain_pddl'] == blocks.DOMAIN
        assert record['problem_pddl'] == blocks.problem(pid, task['objects'], task['initial'], task['goal'])
        assert (out / 'problems' / (pid + '.pddl')).read_text() == record['problem_pddl']
        predicates = set().union(*(a.pre | a.add | a.delete for a in blocks.actions(task['objects'])))
        assert set(record['grounded_predicates']) == predicates
        exact = {state: len(states) - i - 1 for i, state in enumerate(states)}
        sampled = record['sampled_states']
        assert len(sampled) == min(manifest['config']['samples'], len(states))
        assert len({frozenset(s['predicates']) for s in sampled}) == len(sampled)
        assert sampled[0]['predicates'] == sorted(states[0]) and sampled[-1]['predicates'] == sorted(states[-1])
        for sample in sampled:
            assert sample['optimal_cost_to_go'] == exact[frozenset(sample['predicates'])]
            assert sample['label_method'] == 'optimal-plan-suffix'
        labels += len(sampled)
    exported = []
    splits = {}
    for split in ('train', 'validation', 'test'):
        rr = [json.loads(line) for line in (out / (split + '.jsonl')).read_text().splitlines()]
        assert all(record == records[record['problem_id']] for record in rr)
        exported.extend(record['problem_id'] for record in rr)
        splits[split] = len(rr)
    assert len(exported) == len(set(exported)) and set(exported) == set(records)
    assert {pid for pid, row in attempts.items() if row['status'] == 'solved'} == set(records)
    result = dict(valid=True, generated=len(tasks), attempted=len(attempts), verified_problems=len(records),
                  verified_labels=labels, splits=splits, state_space_enumerated=False)
    atomic_json(out / 'validation_report.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset), indent=2))
