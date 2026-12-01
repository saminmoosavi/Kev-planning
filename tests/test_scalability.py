import unittest
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.scalability import generate, sample_trajectory, SIZES


class ScalabilityTests(unittest.TestCase):
    def test_generation(self):
        tasks = generate(42, 10)
        self.assertEqual(tasks, generate(42, 10))
        self.assertEqual(len({t['problem_id'] for t in tasks}), 50)
        for n in SIZES:
            group = [t for t in tasks if len(t['objects']) == n]
            self.assertEqual(len(group), 10)
            self.assertGreaterEqual(len({len(t['initial_tower_heights']) for t in group}), 4)
            for t in group:
                self.assertTrue(blocks.valid(frozenset(t['initial']), t['objects']))
                self.assertTrue(blocks.valid(frozenset(t['goal']), t['objects']))
                self.assertGreaterEqual(t['changed_supports'], max(3, n // 3))

    def test_verified_suffix_labels_and_endpoints(self):
        objects = ['a', 'b', 'c']
        initial = frozenset(['handempty', 'ontable a', 'ontable b', 'ontable c', 'clear a', 'clear b', 'clear c'])
        states = trajectory(initial, ['pick-up a', 'stack a b', 'pick-up c', 'stack c a'], blocks.actions(objects))
        labels = sample_trajectory(states, 3)
        self.assertEqual([r['optimal_cost_to_go'] for r in labels], [4, 2, 0])
        self.assertEqual(labels[0]['predicates'], sorted(initial))
        self.assertEqual(labels[-1]['predicates'], sorted(states[-1]))
        self.assertEqual(len(sample_trajectory(states, 50)), 5)
        with self.assertRaises(ValueError):
            sample_trajectory([initial, initial], 50)

class PlannerIntegrationTests(unittest.TestCase):
    def test_real_runner_contract_with_mocked_planner(self):
        from dataclasses import fields
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from run_fd_benchmarks import Result
        from planning_dataset.scalability import worker
        objects = ['a', 'b', 'c']
        task = dict(problem_id='integration', objects=objects,
                    initial=['handempty', 'ontable a', 'ontable b', 'ontable c', 'clear a', 'clear b', 'clear c'],
                    goal=['on a b'])
        for code, expected in [(0, 'solved'), (22, 'memory_failure'), (23, 'timeout'), (33, 'planner_failure')]:
            with TemporaryDirectory() as tmp:
                out = Path(tmp)
                for name in ('plans', 'records', 'attempts'):
                    (out / name).mkdir()
                stdout, stderr, plan = [out / name for name in ('stdout', 'stderr', 'plan')]
                stdout.write_text('INFO planner memory limit: 8192 MB\n')
                stderr.write_text('')
                plan.write_text('(pick-up a)\n(stack a b)\n; cost = 2 (unit cost)\n')
                values = {field.name: None for field in fields(Result)}
                values.update(solved=code == 0, timeout=False, returncode=code, wall_time_s=.1,
                              plan_cost=2, plan_length=2, stdout_file=str(stdout), stderr_file=str(stderr),
                              sas_plan_file=str(plan))
                with patch('planning_dataset.scalability.run_task', return_value=Result(**values)) as runner:
                    row = worker(task, dict(fd='/unused', timeout=300, memory_mib=8192, samples=50), tmp)
                self.assertEqual(row['status'], expected)
                self.assertEqual(runner.call_args.args[2], out / 'runs' / 'integration')
                self.assertEqual(runner.call_args.args[3:7], ('astar(lmcut())', None, 300, 8192))
                self.assertEqual((out / 'records' / 'integration.json').exists(), code == 0)
                if code == 0:
                    (out / 'attempts' / 'integration.json').unlink()
                    with patch('planning_dataset.scalability.run_task', side_effect=AssertionError('must recover without search')):
                        recovered = worker(task, dict(fd='/unused', timeout=300, memory_mib=8192, samples=50), tmp)
                    self.assertEqual(recovered, row)
                    self.assertTrue((out / 'attempts' / 'integration.json').exists())


    def test_wall_watchdog_kills_planner_tree(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import time
        from planning_dataset.scalability import worker
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ('plans', 'records', 'attempts', 'problems'):
                (out / name).mkdir()
            fake = out / 'fake_fd.py'
            fake.write_text("import subprocess,sys\nsubprocess.run([sys.executable, '-c', 'import time;time.sleep(30)'])\n")
            start = time.monotonic()
            row = worker(dict(problem_id='watchdog', objects=['a']),
                         dict(fd=str(fake), timeout=1, memory_mib=8192, samples=50), tmp)
            self.assertLess(time.monotonic() - start, 4)
            self.assertEqual(row['status'], 'timeout')
            self.assertTrue(row['wall_timeout'])
            self.assertFalse(list((out / 'records').glob('*.json')))


if __name__ == '__main__':
    unittest.main()
