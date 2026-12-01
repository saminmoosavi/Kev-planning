import tempfile
from pathlib import Path
import unittest
from planning_dataset.lama_scalability import verify_plan


class LamaComparisonTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(problem_id='test', objects=['a', 'b'],
                         initial=['handempty', 'clear a', 'clear b', 'ontable a', 'ontable b'],
                         goal=['on a b'])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.plan = Path(self.tmp.name) / 'plan'
        self.plan.write_text('(pick-up a)\n(stack a b)\n; cost = 2 (unit cost)\n')

    def test_known_and_unknown_optimality(self):
        row = verify_plan(self.plan, self.task, 2)
        self.assertEqual(row['absolute_gap'], 0)
        self.assertEqual(row['relative_gap_percent'], 0)
        self.assertEqual(row['optimality_status'], 'matches_known_optimum')
        row = verify_plan(self.plan, self.task, None)
        self.assertIsNone(row['absolute_gap'])
        self.assertIsNone(row['relative_gap_percent'])
        self.assertEqual(row['solution_cost_upper_bound'], 2)
        self.assertEqual(row['optimality_status'], 'optimality_unknown')

    def test_suboptimal_plan_gap(self):
        self.plan.write_text('(pick-up a)\n(put-down a)\n(pick-up a)\n(stack a b)\n; cost = 4 (unit cost)\n')
        row = verify_plan(self.plan, self.task, 2)
        self.assertEqual(row['absolute_gap'], 2)
        self.assertEqual(row['relative_gap_percent'], 100)
        self.assertEqual(row['optimality_status'], 'suboptimal_to_known_optimum')

    def test_invalid_certificate_and_goal_rejected(self):
        self.plan.write_text('(pick-up a)\n; cost = 1 (unit cost)\n')
        with self.assertRaises(ValueError):
            verify_plan(self.plan, self.task, None)
        self.plan.write_text('(pick-up a)\n(stack a b)\n; cost = 3 (unit cost)\n')
        with self.assertRaises(ValueError):
            verify_plan(self.plan, self.task, None)
        self.plan.write_text('(pick-up a)\n(stack a b)\n; cost = 2 (unit cost)\n')
        with self.assertRaises(ValueError):
            verify_plan(self.plan, self.task, 4)


if __name__ == '__main__':
    unittest.main()
