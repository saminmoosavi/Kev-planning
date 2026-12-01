import json
from pathlib import Path
import random
import tempfile
import sqlite3
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from planning_dataset import blocks
from planning_dataset.model import reverse_bfs, trajectory
from planning_dataset.pipeline import generate, sample, export, worker
from planning_dataset.planner import solve

class ModelTests(unittest.TestCase):
    def setUp(self):
        self.objects = ['a', 'b', 'c']
        self.actions = blocks.actions(self.objects)
        self.initial = frozenset(['handempty', 'ontable a', 'ontable b', 'ontable c', 'clear a', 'clear b', 'clear c'])

    def test_graph_and_distances(self):
        goal = frozenset(['on a b'])
        distances = reverse_bfs(self.initial, goal, self.actions)
        self.assertEqual(distances[self.initial], 2)
        for state, distance in distances.items():
            self.assertTrue(blocks.valid(state, self.objects))
            if goal <= state: self.assertEqual(distance, 0)
            else:
                self.assertEqual(distance, 1 + min(distances[a.apply(state)] for a in self.actions if a.pre <= state))

    def test_invalid_and_inapplicable(self):
        self.assertFalse(blocks.valid(self.initial | {'holding a'}, self.objects))
        self.assertFalse(blocks.valid(frozenset(['on a b', 'on b a', 'ontable c', 'clear c', 'handempty']), self.objects))
        with self.assertRaises(ValueError): trajectory(self.initial, ['stack a b'], self.actions)
        with self.assertRaises(ValueError): reverse_bfs(self.initial, frozenset(['on a b']), self.actions, 1)

    def test_generation(self):
        tasks = generate(1000, 42, 3, 6)
        self.assertEqual(tasks, generate(1000, 42, 3, 6))
        self.assertEqual(len({t['problem_id'] for t in tasks}), 1000)
        self.assertEqual({len(t['objects']) for t in tasks}, {3, 4, 5, 6})
        for t in tasks:
            self.assertTrue(blocks.valid(frozenset(t['initial']), t['objects']))
            self.assertFalse(set(t['goal']) <= set(t['initial']))

    def test_sampling_reachable_distinct(self):
        states = trajectory(self.initial, ['pick-up a', 'stack a b'], self.actions)
        sampled = sample(self.initial, states, self.actions, 50, random.Random(1))
        graph = reverse_bfs(self.initial, frozenset(), self.actions)
        self.assertLessEqual(len(sampled), 50)
        self.assertTrue(set(sampled) <= set(graph))
        self.assertEqual(set.union(*sampled.values()), {'optimal', 'random', 'perturbed_optimal'})

    def test_exports_resume_and_splits(self):
        tasks = generate(10, 1, 3, 4)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'records').mkdir()
            for task in tasks:
                (out / 'records' / (task['problem_id'] + '.json')).write_text(json.dumps(task))
            self.assertEqual(export(out, tasks, 1), dict(train=8, validation=1, test=1))
            before = [(out / (s + '.jsonl')).read_bytes() for s in ['train', 'validation', 'test']]
            export(out, tasks, 1)
            after = [(out / (s + '.jsonl')).read_bytes() for s in ['train', 'validation', 'test']]
            self.assertEqual(before, after)
            ids = [json.loads(line)['problem_id'] for content in before for line in content.splitlines()]
            self.assertEqual(len(set(ids)), 10)

    def test_worker_cache_and_interrupted_resume(self):
        task = generate(1, 17, 3, 3)[0]
        actions = blocks.actions(task['objects'])
        goal = frozenset(task['goal'])
        calls = []
        def exact_solver(fd, root, pid, objects, initial, goal, actions, timeout):
            calls.append(initial)
            distances = reverse_bfs(initial, goal, actions)
            state = initial
            states, plan = [state], []
            while distances[state]:
                action = next(a for a in actions if a.pre <= state and distances[a.apply(state)] == distances[state] - 1)
                state = action.apply(state)
                states.append(state)
                plan.append(action.name)
            return plan, states
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ('records', 'plans', 'work'): (out / name).mkdir()
            with sqlite3.connect(out / 'cache.sqlite') as connection:
                connection.execute('CREATE TABLE costs (key TEXT PRIMARY KEY, cost INTEGER)')
            config = dict(fd='/unused', samples=10, timeout=1, labeler='fd', bfs_limit=1000)
            with patch('planning_dataset.pipeline.solve', side_effect=exact_solver):
                worker(task, config, tmp)
                first = (out / 'records' / (task['problem_id'] + '.json')).read_bytes()
                self.assertGreater(len(calls), 1)
                # Simulate an interruption before final record commit; cache survives.
                (out / 'records' / (task['problem_id'] + '.json')).unlink()
                calls.clear()
                worker(task, config, tmp)
                self.assertEqual(len(calls), 1)  # Original FD solve is always required.
                self.assertEqual(first, (out / 'records' / (task['problem_id'] + '.json')).read_bytes())

    def test_reject_bad_certificates_and_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'plan'
            cases = [
                ('(pick-up a)\n; cost = 2 (unit cost)\n', 2, 1),
                ('(pick-up a)\n; cost = 1 (general cost)\n', 1, 1),
                ('(pick-up a)\n; cost = 1 (unit cost)\n', 1, 1),
                ('(stack a b)\n; cost = 1 (unit cost)\n', 1, 1),
            ]
            for content, cost, length in cases:
                path.write_text(content)
                result = SimpleNamespace(returncode=0, timeout=False, solved=True,
                                         sas_plan_file=str(path), plan_cost=cost, plan_length=length)
                with patch('planning_dataset.planner.run_task', return_value=result):
                    with self.assertRaises(ValueError):
                        solve('/unused', tmp, 'test', self.objects, self.initial,
                              frozenset(['on a b']), self.actions, 1)

    def test_reject_unverified_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rc, timeout, solved in [(21, True, True), (0, False, False), (1, False, True)]:
                result = SimpleNamespace(returncode=rc, timeout=timeout, solved=solved, sas_plan_file=None)
                with patch('planning_dataset.planner.run_task', return_value=result):
                    with self.assertRaises(ValueError):
                        solve('/unused', tmp, 'test', self.objects, self.initial, frozenset(['on a b']), self.actions, 1)

if __name__ == '__main__': unittest.main()
