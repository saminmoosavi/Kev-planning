import importlib.util
import unittest
HAVE=all(importlib.util.find_spec(x) for x in ['torch','scipy'])
if HAVE:
    import numpy as np
    import torch
    from planning_dataset.sokoban import Board,DOMAIN
    from planning_dataset.constraints import sokoban_layer
    from planning_dataset.sokoban_oracle import context,fit_problem,optimize_conservative,solve_lp

@unittest.skipUnless(HAVE,'Requires optional PyTorch/SciPy dependencies')
class SokobanOracleTests(unittest.TestCase):
    def record(self):
        board=Board(3,tuple(range(9)),(5,));initial=(3,(4,));edges,d=board.enumerate(initial)
        samples=[dict(predicates=sorted(board.atoms(s)),optimal_cost_to_go=cost) for s,cost in d.items()]
        return dict(problem_id='test-sokoban',domain_pddl=DOMAIN,problem_pddl=board.problem('test-sokoban',initial),
            grounded_predicates=board.predicates(),initial_state=sorted(board.atoms(initial)),goal_predicates=['box-at '+board.name(5)],
            optimal_cost=d[initial],sampled_states=samples,sokoban=dict(n=3,boxes=1,floors=list(range(9)),goals=[5],initial=[3,[4]],split='train',layout_key='test'))

    def test_deadlock_distances_and_legal_transitions(self):
        r=self.record();ctx=context(r);board=ctx['board'];initial=(3,(4,));edges,d=board.enumerate(initial)
        self.assertEqual(len(ctx['states']),len(edges))
        self.assertEqual(len(ctx['source']),sum(len(v) for v in edges.values()))
        for state,i in ctx['index'].items():self.assertEqual(ctx['dist'][i],d.get(state,-1))
        self.assertGreater(np.sum(ctx['dist']<0),0)
        self.assertTrue(np.any(ctx['dist'][ctx['target']]<0))

    def test_invariants_and_exact_goal_completions(self):
        ctx=context(self.record());layer=ctx['layer'];features=ctx['features']
        self.assertTrue(torch.equal(layer.fixed_effect_matrix,layer.action_effect_matrix))
        self.assertEqual(ctx['goal_features'].shape[0],8)
        # Only robot predicates may be unknown at a goal; boxes and clear are fixed.
        unknown=[p for p,m in zip(layer.predicates,layer.goal_unknown) if m]
        self.assertTrue(all(p.startswith('at-robot ') for p in unknown))
        w=torch.randn(len(layer.predicates),dtype=torch.float64,requires_grad=True)
        finite=ctx['dist']>=0
        out=layer(w,torch.tensor(features[finite],dtype=torch.float64),torch.tensor(ctx['dist'][finite],dtype=torch.float64))
        out.mse.backward();self.assertTrue(torch.isfinite(w.grad).all())
        bound=out.goal_lower_bound.detach().item()
        self.assertLessEqual(bound,(ctx['goal_features']@out.weights.detach().numpy()).min()+1e-7)

    def test_both_oracles_and_layer_guarantees(self):
        result=fit_problem(self.record())
        for variant in result['modes'].values():
            for key in ['consistency_violations','raw_consistency_violations','admissibility_violations','goal_zero_violations']:
                self.assertEqual(variant['checks'][key],0)
            self.assertEqual(variant['metrics']['states'],len(self.record()['sampled_states']))
            self.assertGreater(variant['checks']['deadlock_states'],0)
            self.assertGreater(variant['checks']['transitions_touching_deadlocks'],0)
        for solution in result['solutions'].values():self.assertEqual(solution['lp']['status'],0)
        # Existing conservative-oracle interface dispatches without changing Blocksworld.
        from planning_dataset.conservative_oracle import optimize
        layer,w,out,lp=optimize(self.record());self.assertEqual(lp['status'],0)

    def test_corrupt_label_and_sidecar_rejected(self):
        record=self.record();record['sampled_states'][0]['optimal_cost_to_go']+=1
        with self.assertRaisesRegex(ValueError,'Inexact'):context(record)
        record=self.record();record['_deadlocks']=dict(complete=True,unsolvable_states=[[3,[4]]])
        with self.assertRaisesRegex(ValueError,'deadlock'):context(record)

if __name__=='__main__':unittest.main()
