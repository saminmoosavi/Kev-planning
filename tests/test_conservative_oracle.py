import importlib.util
import unittest
HAVE_DEPS=all(importlib.util.find_spec(x) for x in ['torch','scipy'])
if HAVE_DEPS:
    import numpy as np
    import torch
    from planning_dataset.conservative_oracle import optimize,auxiliary_loss
    from planning_dataset.constraints import PotentialConstraintLayer
    from planning_dataset.model import Action
    import test_oracle as oracle_tests

@unittest.skipUnless(HAVE_DEPS,'Requires torch and scipy')
class ConservativeOracleTests(unittest.TestCase):
    def test_lp_matches_bound_objective(self):
        record=oracle_tests.OracleTests().record()
        layer,w,out,lp=optimize(record)
        self.assertEqual(lp['solver_status'],0)
        self.assertLessEqual(lp['lp_max_residual'],1e-7)
        self.assertAlmostEqual(out.raw_heuristic.mean().item(),lp['solver_objective'])
        self.assertLessEqual((layer.action_effect_matrix@w).max().item(),1+1e-7)
        self.assertTrue(torch.allclose(layer.goal_bound(w),out.goal_lower_bound))
        self.assertGreaterEqual(lp['solver_objective'],-1e-7)
        # The LP objective is at least that of any feasible random test vector.
        generator=torch.Generator().manual_seed(0)
        features=torch.tensor([[float(p in s['predicates']) for p in record['grounded_predicates']] for s in record['sampled_states']],dtype=torch.float64)
        for _ in range(20):
            random=torch.randn(len(w),generator=generator,dtype=torch.float64)
            self.assertGreaterEqual(lp['solver_objective']+1e-7,layer(random,features).raw_heuristic.mean().item())

    def test_complete_goal_has_no_auxiliary_lp_variables(self):
        record=oracle_tests.OracleTests().record()
        record['goal_predicates']=record['initial_state']
        layer,w,out,lp=optimize(record)
        self.assertEqual(lp['unknown_predicates'],0)
        self.assertAlmostEqual(out.goal_lower_bound.item(),sum(w[i].item() for i,p in enumerate(record['grounded_predicates']) if p in record['goal_predicates']))

    def test_auxiliary_restores_dead_gradient(self):
        layer=PotentialConstraintLayer(['p','q'],[],['q'],complete_goal=True)
        w=torch.tensor([.3,-.2],dtype=torch.float64,requires_grad=True)
        states=torch.eye(2,dtype=torch.float64);labels=torch.tensor([1.,0.],dtype=torch.float64)
        out=layer(w,states,labels)
        primary=torch.autograd.grad(out.mse,w,retain_graph=True)[0]
        auxiliary=torch.autograd.grad(auxiliary_loss(out,labels),w)[0]
        self.assertEqual(primary.norm().item(),0)
        self.assertGreater(auxiliary.norm().item(),0)
        self.assertTrue(torch.autograd.gradcheck(lambda x:auxiliary_loss(layer(x,states,labels),labels),(w,)))
        self.assertAlmostEqual(auxiliary_loss(out,labels).item(),2.25)

    def test_all_goal_auxiliary_zero_and_connected(self):
        layer=PotentialConstraintLayer(['p'],[],['p'],complete_goal=True)
        w=torch.tensor([1.],dtype=torch.float64,requires_grad=True)
        out=layer(w,torch.ones((1,1)),torch.zeros(1))
        loss=auxiliary_loss(out,torch.zeros(1));loss.backward()
        self.assertEqual(loss.item(),0);self.assertIsNotNone(w.grad)

if __name__=='__main__':unittest.main()
