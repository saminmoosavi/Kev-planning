"""Standalone logit diagnostic tests. Existing training/oracle files are read-only."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import direct_logit_optimization as diagnostic
from planning_dataset.potential_training import features,potential_loss
from planning_dataset.constraints import blocksworld_layer


class DirectLogitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.problems,cls.checks=diagnostic.load_problems('blocksworld-repair-v1','potential-runs/oracle-overfit')

    def test_exact_subset_state_and_edge_counts(self):
        self.assertEqual(len(self.problems),10)
        self.assertEqual(sum(r['states'] for r in self.checks),284)
        self.assertEqual(sum(r['non_goal_states'] for r in self.checks),276)
        self.assertEqual(sum(r['consistency_edges'] for r in self.checks),764)

    def test_softmax_expectation_matches_wrapper_expression(self):
        z=torch.randn((16,9),requires_grad=True)
        actual=diagnostic.expected_weights(z)
        expected=z.float().softmax(-1).double() @ z.new_tensor(diagnostic.LEVELS).double()
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(actual.dtype,torch.float64)
        self.assertTrue((actual.abs()<8).all())
        actual.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.abs().sum(),0)

    def test_independent_vectorized_adam_matches_serial_trials(self):
        problem=self.problems[0]
        trials=[diagnostic.Trial('random',2,.01),diagnostic.Trial('zero',0,.001)]
        with patch('torch.load',side_effect=AssertionError('Checkpoint loading forbidden')):
            records,curves,states,arrays,_=diagnostic.fit_problem(problem,trials,3,1,.1)
        for i,trial in enumerate(trials):
            z=torch.nn.Parameter(diagnostic.initial_logits(len(problem.predicates),trial))
            opt=torch.optim.Adam([z],lr=trial.lr)
            layer=blocksworld_layer(problem.record)
            x=features(problem.states,problem.predicates)
            for _ in range(3):
                opt.zero_grad()
                potential_loss(layer(diagnostic.expected_weights(z),x),problem.labels,.1)[0].backward()
                opt.step()
            torch.testing.assert_close(torch.tensor(arrays['final_logits'][i]),z,rtol=2e-6,atol=1e-7)
        self.assertTrue(all(r['maximum_gradient_norm']>0 for r in records))
        self.assertTrue(all(r['final_admissibility_violations']==r['final_consistency_violations']==r['final_goal_state_violations']==0 for r in records))

    def test_zero_initialization_is_deterministic_and_updates(self):
        trials=[diagnostic.Trial('zero',0,.01),diagnostic.Trial('zero',2,.01)]
        records,curves,_,arrays,_=diagnostic.fit_problem(self.problems[0],trials,30,5,.1)
        torch.testing.assert_close(torch.tensor(arrays['final_logits'][0]),torch.tensor(arrays['final_logits'][1]),rtol=0,atol=0)
        self.assertTrue((torch.tensor(arrays['final_logits'][0]).abs()>0).any())
        initial=next(r for r in curves if r['step']==0)
        self.assertLess(records[0]['best_total_loss'],initial['total_loss'])
        self.assertEqual(initial['normalization_scale'],1)

    def test_protected_sources_and_checkpoints_detect_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'planning_dataset').mkdir()
            source=root/'planning_dataset'/'constraints.py'
            source.write_text('original source')
            old=root/'potential-runs'/'old'
            old.mkdir(parents=True)
            (old/'training.pt').write_bytes(b'opaque old checkpoint')
            out=root/'potential-runs'/'diagnostic'
            out.mkdir()
            before=diagnostic.protected_snapshot(root,out)
            (out/'summary.json').write_text('own output')
            after=diagnostic.protected_snapshot(root,out)
            self.assertTrue(diagnostic.verify_snapshot(before,after)['unchanged'])
            source.write_text('changed')
            after=diagnostic.protected_snapshot(root,out)
            self.assertFalse(diagnostic.verify_snapshot(before,after)['unchanged'])
            self.assertIn(str(source),diagnostic.verify_snapshot(before,after)['changed_or_deleted'])


if __name__=='__main__':
    unittest.main()
