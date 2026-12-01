import itertools
import unittest
import numpy as np
import torch
from planning_dataset.model import Action
from planning_dataset.constraints import PotentialConstraintLayer
from planning_dataset.action_oracle import solve_action_lp


class ActionOracleTests(unittest.TestCase):
    def test_uncertain_add_and_delete_are_bounded_for_all_applicable_states(self):
        actions = [Action('set-q', frozenset(['p']), frozenset(['q']), frozenset()),
                   Action('unset-p', frozenset(), frozenset(), frozenset(['p']))]
        layer = PotentialConstraintLayer(['p','q'], actions, ['q'])
        samples = np.asarray([[1,0],[0,0],[1,1]], dtype=float)
        weights, output, lp = solve_action_lp(layer, samples)
        self.assertEqual(lp['uncertain_add_predicates'], 1)
        self.assertEqual(lp['uncertain_delete_predicates'], 1)
        self.assertEqual(lp['unknown_goal_predicates'], 1)
        self.assertLessEqual(output.scale.item(), 1+1e-7)
        for values in itertools.product([0.,1.], repeat=2):
            source = frozenset(p for p,v in zip(layer.predicates,values) if v)
            hs = layer(weights, torch.tensor([values],dtype=torch.float64)).heuristic.item()
            if 'q' in source:
                self.assertLessEqual(hs, 1e-7)
            for action in actions:
                if action.pre <= source:
                    dest = action.apply(source)
                    ht = layer(weights, torch.tensor([[float(p in dest) for p in layer.predicates]],dtype=torch.float64)).heuristic.item()
                    self.assertLessEqual(hs-ht, 1+1e-7)

    def test_fixed_action_known_objective(self):
        action = Action('finish', frozenset(['p']), frozenset(['q']), frozenset(['p']))
        layer = PotentialConstraintLayer(['p','q'], [action], ['q'], complete_goal=True, mutex_groups=[['p','q']], action_costs=[2.])
        weights, output, lp = solve_action_lp(layer, np.asarray([[1.,0.],[0.,1.]]))
        self.assertAlmostEqual(lp['solver_objective'], 1.)
        np.testing.assert_allclose(output.heuristic.numpy(), [2.,0.],atol=1e-7)
        self.assertEqual(lp['auxiliary_variables'], 0)

    def test_negative_unknown_goal_weights_are_included(self):
        # A separate unchanging atom must not inflate the goal lower bound.
        actions = [Action('finish', frozenset(['p']), frozenset(['q']), frozenset(['p']))]
        layer = PotentialConstraintLayer(['p','q','r'], actions, ['q'], mutex_groups=[['p','q']])
        w, out, lp = solve_action_lp(layer, np.asarray([[1.,0.,1.],[0.,1.,1.]]))
        self.assertEqual(lp['unknown_goal_predicates'],1)
        for r in (0.,1.):
            goal = layer(w, torch.tensor([[0.,1.,r]],dtype=torch.float64))
            self.assertLessEqual(goal.heuristic.item(),1e-7)
        self.assertAlmostEqual(out.raw_heuristic.mean().item(),lp['solver_objective'])

class LargeNoEnumerationTests(unittest.TestCase):
    def test_existing_eight_block_worker_never_calls_graph_or_bfs(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from planning_dataset.action_oracle_benchmark import worker
        candidates=[json.loads(p.read_text()) for p in Path('blocksworld-scalability/records').glob('*.json')]
        record=next(r for r in candidates if len(r['objects'])==8)
        with patch('planning_dataset.oracle.state_graph',side_effect=AssertionError('large graph forbidden')), \
             patch('planning_dataset.model.reverse_bfs',side_effect=AssertionError('large BFS forbidden')):
            row=worker(record,60,1e-7)
        self.assertFalse(row['checks']['complete_state_space_enumerated'])
        self.assertEqual(row['checks']['action_consistency_violations'],0)
        self.assertEqual(row['metrics']['admissibility_violations'],0)
        self.assertTrue(row['checks']['differentiable_gradient_finite'])


if __name__ == '__main__':
    unittest.main()
