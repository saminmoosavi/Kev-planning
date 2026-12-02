"""Offline oracle tests; never load model checkpoints or execute KEV."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from experiments.oracle_overfit import (BoundedLPView,solve_raw_lp,solve_clipped,
    evaluate_weights,preflight)
from planning_dataset.constraints import PotentialConstraintLayer,blocksworld_layer
from planning_dataset.model import Action
from planning_dataset.potential_training import load_split,balanced_subset,potential_loss,features
from train_potential import mean_stats


class OverfitOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads(Path('configs/potential/overfit.yaml').read_text())
        cls.problems=balanced_subset(load_split(cls.config['data'],'train'),10)

    def test_selection_exact_labels_and_no_checkpoint_loading(self):
        with patch('torch.load',side_effect=AssertionError('Checkpoint loading forbidden')):
            selected,checked=preflight(self.config,None)
        self.assertEqual([p.record['problem_id'] for p in selected],checked['problem_ids'])
        self.assertEqual(sum(len(p.states) for p in selected),284)
        self.assertEqual(sum(int((p.labels>0).sum()) for p in selected),276)
        self.assertTrue(checked['exact_labels_verified_by_offline_graph'])
        self.assertEqual([len(p.record['objects']) for p in selected],[3,3,4,4,5,5,6,6,3,3])

    def test_explicit_server_ids_match_and_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ids.json'
            p.write_text(json.dumps([x.record['problem_id'] for x in self.problems]))
            _,checked=preflight(self.config,p)
            self.assertTrue(checked['server_problem_ids_verified'])
            p.write_text(json.dumps(list(reversed(checked['problem_ids']))))
            with self.assertRaises(ValueError):
                preflight(self.config,p)

    def test_box_view_preserves_layer_and_enforces_pointer_range(self):
        problem=self.problems[0]
        layer=blocksworld_layer(problem.record)
        before={k:v.clone() for k,v in layer.state_dict().items()}
        x=features(problem.states,problem.predicates).numpy()[problem.labels.numpy()>0]
        w,info=solve_raw_lp(layer,x,7.99999999,10)
        self.assertLessEqual(w.abs().max(),8.)
        self.assertEqual(info['box_inequalities'],2*len(problem.predicates))
        self.assertEqual(info['solver_status'],0)
        for k,v in before.items():
            torch.testing.assert_close(layer.state_dict()[k],v,rtol=0,atol=0)
        out=layer(w,torch.tensor(x))
        self.assertAlmostEqual(out.raw_heuristic.mean().item(),info['solver_objective'])
        self.assertLessEqual(out.scale,1+1e-7)

    def test_raw_and_clipped_objectives_are_not_interchangeable(self):
        # Raw max=.5 but clipped max=1 for bounded potentials, established
        # independently by exhaustive grid and the action constraint -wp-wq<=1.
        action=Action('finish',frozenset(['p','q']),frozenset(),frozenset(['p','q']))
        layer=PotentialConstraintLayer(['p','q'],[action],[],complete_goal=True)
        x=np.eye(2)
        _,lp=solve_raw_lp(layer,x,2.,10)
        w,cert=solve_clipped(layer,x,2.,10)
        self.assertAlmostEqual(lp['solver_objective'],.5)
        self.assertTrue(cert['optimal'])
        self.assertAlmostEqual(cert['replayed_objective'],1.)
        grid=[]
        for p in range(-2,3):
            for q in range(-2,3):
                if -p-q<=1:
                    grid.append(layer(torch.tensor([p,q],dtype=torch.float64),torch.eye(2,dtype=torch.float64)).heuristic.mean().item())
        self.assertAlmostEqual(cert['replayed_objective'],max(grid))
        self.assertLessEqual(cert['objective_layer_error'],1e-7)

    def test_partial_goal_certificate_uses_actual_conservative_bound(self):
        problem=self.problems[0]
        layer=blocksworld_layer(problem.record)
        x=features(problem.states,problem.predicates).numpy()[problem.labels.numpy()>0]
        w,info=solve_clipped(layer,x,7.99999999,10)
        out=layer(w,torch.tensor(x))
        self.assertTrue(info['optimal'])
        self.assertAlmostEqual(float(out.heuristic.mean()),info['solver_objective'])
        self.assertGreater(layer.goal_unknown.sum(),0)
        self.assertAlmostEqual(float(out.goal_lower_bound),float(layer.goal_bound(out.weights)))

    def test_metrics_match_training_loss_and_macro_aggregation(self):
        results=[]
        edges=0
        for p in self.problems[:2]:
            layer=blocksworld_layer(p.record)
            x=features(p.states,p.predicates)
            w,_=solve_raw_lp(layer,x.numpy()[p.labels.numpy()>0],7.99999999,10)
            output,stats,counts=evaluate_weights(p,layer,w,.1)
            loss,primary,aux=potential_loss(layer(w,x),p.labels,.1)
            self.assertAlmostEqual(stats['primary_loss'],float(primary))
            self.assertAlmostEqual(stats['total_loss'],float(loss))
            self.assertAlmostEqual(stats['mae'],float((output.heuristic-p.labels).abs().mean()))
            self.assertAlmostEqual(stats['rmse'],float((output.heuristic-p.labels).square().mean().sqrt()))
            results.append(stats)
            edges+=stats['consistency_edges']
        aggregate=mean_stats(results)
        self.assertAlmostEqual(aggregate['primary_loss'],sum(s['primary_loss'] for s in results)/2)
        self.assertEqual(aggregate['consistency_edges'],edges)
        self.assertEqual(aggregate['admissibility_violations'],0)


if __name__=='__main__':
    unittest.main()
