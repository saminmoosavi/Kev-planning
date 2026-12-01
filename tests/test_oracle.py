"""Analytic and exhaustive checks for the optional offline LP benchmark."""
import importlib.util
import unittest
from unittest.mock import patch

HAVE_SCIPY = importlib.util.find_spec('scipy') is not None
if HAVE_SCIPY:
    import numpy as np
    from planning_dataset import blocks
    from planning_dataset.oracle import state_graph, exact_distances, fit_problem, metrics, aggregate, linprog

@unittest.skipUnless(HAVE_SCIPY, 'Install requirements-oracle.txt for LP tests')
class OracleTests(unittest.TestCase):
    def record(self, n=3):
        objects = [f'b{i}' for i in range(n)]
        actions = blocks.actions(objects)
        predicates = sorted(set().union(*(a.pre | a.add | a.delete for a in actions)))
        states, _, features, _, reverse, _ = state_graph(tuple(objects), tuple(predicates))
        goal = {'on b0 b1'}
        goals = np.asarray([i for i,s in enumerate(states) if goal <= s], dtype=int)
        distances = exact_distances(reverse, goals)
        return dict(problem_id='oracle-test', objects=objects, grounded_predicates=predicates,
                    goal_predicates=sorted(goal), initial_state=sorted(states[0]), optimal_cost=int(distances[0]),
                    sampled_states=[dict(predicates=sorted(s),optimal_cost_to_go=int(d)) for s,d in zip(states,distances)])

    def test_graph_complete_and_transition_deduplication(self):
        for n, count in [(3,22),(4,125),(5,866),(6,7057)]:
            r = self.record(n)
            _, _, features, edges, _, deltas = state_graph(tuple(r['objects']),tuple(r['grounded_predicates']))
            self.assertEqual(len(features),count)
            expected={tuple(features[b]-features[a]) for a,b in edges}
            self.assertEqual(expected,{tuple(row) for row in deltas.toarray()})

    def test_partial_goals_signed_bounds_and_full_graph_checks(self):
        r = self.record()
        with patch('planning_dataset.oracle.linprog', wraps=linprog) as solver:
            result = fit_problem(r)
        self.assertTrue(all(bound==(None,None) for bound in solver.call_args.kwargs['bounds']))
        self.assertGreater(result['checks']['goal_states'],1)
        self.assertAlmostEqual(result['average_unclipped_heuristic'],result['solver_objective'])
        self.assertGreaterEqual(result['average_unclipped_heuristic'],-1e-7)
        w=result['weights'];lower=result['goal_potential_lower_bound'];goal=set(r['goal_predicates'])
        for s in result['samples']:
            potential=sum(w[p] for p in s['predicates'])
            self.assertAlmostEqual(s['unclipped_heuristic'],lower-potential)
            self.assertGreaterEqual(s['heuristic'],0)
            self.assertLessEqual(s['heuristic'],s['exact_cost_to_go']+1e-7)
            if goal<=set(s['predicates']):
                self.assertLessEqual(lower,potential+1e-7)
                self.assertAlmostEqual(s['heuristic'],0)
        for key in ['consistency_violations','raw_consistency_violations','graph_admissibility_violations','goal_zero_violations']:
            self.assertEqual(result['checks'][key],0)

    def test_analytic_two_block_goal(self):
        result=fit_problem(self.record(2))
        initial=result['samples'][0]
        self.assertEqual(initial['exact_cost_to_go'],2)
        self.assertAlmostEqual(initial['heuristic'],2)

    def test_reject_inexact_labels(self):
        r=self.record();r['sampled_states'][0]['optimal_cost_to_go']+=1
        with self.assertRaisesRegex(ValueError,'not exact'):fit_problem(r)

    def test_metric_definitions(self):
        result=metrics(np.array([0.,1.,1.]),np.array([0.,2.,4.]))
        self.assertAlmostEqual(result['mae'],4/3)
        self.assertAlmostEqual(result['rmse'],(10/3)**.5)
        self.assertAlmostEqual(result['tightness'],.375)
        self.assertEqual(result['zero_non_goal_frequency'],0)
        result=metrics(np.array([0.,0.]),np.array([0.,2.]))
        self.assertEqual(result['zero_non_goal_frequency'],1)
        self.assertIsNone(metrics(np.array([0.]),np.array([0.]))['tightness'])

    def test_aggregation(self):
        r=fit_problem(self.record())
        summary=aggregate([r,r])['3']
        self.assertEqual(summary['problems'],2)
        self.assertAlmostEqual(summary['mae'],r['metrics']['mae'])
        self.assertAlmostEqual(summary['rmse'],r['metrics']['rmse'])
        self.assertAlmostEqual(summary['tightness'],r['metrics']['tightness'])

if __name__=='__main__':unittest.main()
