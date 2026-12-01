"""Replay saved LAMA-first plans and verify paired comparisons and preservation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.pipeline import atomic_json
from planning_dataset.lama_scalability import hashes


def audit(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    source = Path(manifest['config']['source'])
    assert hashes(source) == manifest['protected_source_hashes']
    original = json.loads((source / 'manifest.json').read_text())
    assert len(manifest['tasks']) == len(original['tasks']) == 50
    for task, original_task in zip(manifest['tasks'], original['tasks']):
        assert {k: v for k, v in task.items() if k != 'known_optimal_cost'} == original_task
    verified, paired, unknown = 0, 0, 0
    for task in manifest['tasks']:
        pid = task['problem_id']
        row = json.loads((out / 'attempts' / (pid + '.json')).read_text())
        assert row['status'] == 'solved' and row['returncode'] == 0 and not row['timeout']
        assert '--alias lama-first' in row['command']
        log = Path(row['stdout_file']).read_text()
        assert 'lazy_greedy(' in log and 'landmark_sum(' in log and 'ff(' in log
        assert '--overall-time-limit 300s' in row['command']
        assert '--overall-memory-limit 8192M' in row['command']
        primary = json.loads((out / 'plans' / (pid + '.json')).read_text())
        assert row['verified_plans'] and not row['plan_validation_failures']
        for plan_path in row['verified_plans']:
            plan = json.loads(Path(plan_path).read_text())
            raw = Path(plan['source_certificate']).read_text()
            actions = [line.strip()[1:-1] for line in raw.splitlines() if line.strip().startswith('(')]
            cost = int(re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)', raw)[1])
            assert cost == len(actions) == plan['cost'] == plan['length']
            assert actions == plan['actions']
            states = trajectory(frozenset(task['initial']), actions, blocks.actions(task['objects']))
            assert [sorted(s) for s in states] == plan['trajectory']
            assert all(blocks.valid(s, task['objects']) for s in states)
            assert frozenset(task['goal']) <= states[-1]
            assert plan['solution_cost_upper_bound'] == cost
            if task['known_optimal_cost'] is None:
                assert plan['absolute_gap'] is None and plan['relative_gap_percent'] is None
                assert plan['optimality_status'] == 'optimality_unknown'
                assert not (source / 'records' / (pid + '.json')).exists()
                unknown += 1
            else:
                optimal = json.loads((source / 'records' / (pid + '.json')).read_text())['optimal_cost']
                assert task['known_optimal_cost'] == optimal
                assert plan['absolute_gap'] == cost - optimal >= 0
                assert abs(plan['relative_gap_percent'] - 100 * (cost - optimal) / optimal) < 1e-10
                paired += 1
            verified += 1
        assert primary == json.loads(Path(row['verified_plans'][0]).read_text())
        assert row['solution_cost'] == primary['cost'] == row['plan_cost'] == row['plan_length']
        assert row['absolute_gap'] == primary['absolute_gap']
    protected = json.loads((source / 'protected_hashes.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in protected.items())
    report = dict(valid=True, problems=50, verified_plans=verified, known_optimal_comparisons=paired,
                  unknown_optimum_upper_bounds=unknown, original_source_files_unchanged=True,
                  original_dataset_and_implementation_files_unchanged=len(protected))
    atomic_json(out / 'validation_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.results), indent=2))
