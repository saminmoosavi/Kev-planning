import importlib.util
import unittest
HAVE_TORCH=importlib.util.find_spec('torch') is not None
if HAVE_TORCH:
    import torch
    from planning_dataset.constraints import PotentialConstraintLayer,blocksworld_layer,ragged_forward
    from planning_dataset.model import Action
    from planning_dataset import blocks

@unittest.skipUnless(HAVE_TORCH,'Install requirements-constraints.txt for differentiable layer tests')
class ConstraintTests(unittest.TestCase):
    def simple(self):
        action=Action('a',frozenset(['p']),frozenset(['q']),frozenset(['p']))
        return PotentialConstraintLayer(['p','q'],[action],['q'],complete_goal=True,mutex_groups=[['p','q']])

    def test_signed_normalization_mse_gradient(self):
        layer=self.simple();w=torch.tensor([-2.,1.],dtype=torch.float64,requires_grad=True)
        features=torch.eye(2,dtype=torch.float64)
        out=layer(w,features,torch.tensor([1.,0.]))
        self.assertAlmostEqual(out.scale.item(),3)
        self.assertAlmostEqual(out.heuristic[0].item(),1)
        self.assertEqual(out.heuristic[1].item(),0)
        self.assertAlmostEqual(out.mse.item(),0)
        w=torch.tensor([-.2,.3],dtype=torch.float64,requires_grad=True)
        out=layer(w,features,torch.tensor([1.,0.]))
        out.mse.backward();self.assertTrue(torch.isfinite(w.grad).all());self.assertGreater(w.grad.abs().sum(),0)

    def test_gradcheck_all_operations(self):
        layer=self.simple();features=torch.eye(2,dtype=torch.float64);labels=torch.tensor([.7,0.],dtype=torch.float64)
        for values in [[-.21,.32],[-2.1,1.2]]:
            w=torch.tensor(values,dtype=torch.float64,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda x:layer(x,features,labels).mse,(w,)))
        # Partial goal, unknown negative weight, active normalization, nonzero MSE gradient.
        action=Action('a',frozenset(['p']),frozenset(['q']),frozenset(['p']))
        layer=PotentialConstraintLayer(['p','q','r'],[action],['q'],mutex_groups=[['p','q']])
        w=torch.tensor([-2.1,1.2,-.23],dtype=torch.float64,requires_grad=True)
        states=torch.tensor([[1.,0.,0.],[0.,1.,1.]],dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda x:layer(x,states,labels).mse,(w,)))
        layer(w,states,labels).mse.backward();self.assertGreater(w.grad.abs().sum(),0)

    def test_partial_goal_conservative_negative_unknown(self):
        layer=PotentialConstraintLayer(['p','q','r'],[],['p'])
        w=torch.tensor([2.,-3.,4.],dtype=torch.float64,requires_grad=True)
        self.assertEqual(layer.goal_bound(w).item(),-1)
        for q in [0.,1.]:
            for r in [0.,1.]:
                out=layer(w,torch.tensor([[1.,q,r]],dtype=torch.float64))
                self.assertEqual(out.heuristic.item(),0)
        layer.goal_bound(w).backward();self.assertEqual(w.grad.tolist(),[1.,1.,0.])

    def test_general_strips_redundant_effects(self):
        # add q may already hold, delete r may already be false: fixed delta is unsafe.
        action=Action('a',frozenset(['p']),frozenset(['q']),frozenset(['r']))
        layer=PotentialConstraintLayer(['p','q','r'],[action],['q'])
        w=torch.tensor([0.,5.,4.],dtype=torch.float64)
        normalized,scale=layer.normalize(w)
        self.assertEqual(scale.item(),5)
        for q in [0,1]:
            for r in [0,1]:
                source=torch.tensor([1,q,r],dtype=torch.float64)
                target=torch.tensor([1,1,0],dtype=torch.float64)
                self.assertLessEqual(((target-source)@normalized).item(),1+1e-12)

    def test_ragged_batch_and_shared_state_batch(self):
        a=self.simple();b=PotentialConstraintLayer(['p','q','r'],[],['q'],complete_goal=True)
        weights=[torch.tensor([-.2,.3],dtype=torch.float64,requires_grad=True),torch.tensor([-.2,.3,-.1],dtype=torch.float64,requires_grad=True)]
        states=[torch.eye(2,dtype=torch.float64),torch.eye(3,dtype=torch.float64)]
        outputs,loss=ragged_forward([a,b],weights,states,[torch.tensor([1.,0.]),torch.tensor([1.,0.,1.])])
        self.assertAlmostEqual(loss.item(),sum(o.mse.item()*o.heuristic.numel() for o in outputs)/5)
        loss.backward();self.assertTrue(all(w.grad is not None for w in weights))
        batch=a(torch.stack([w.detach() for w in [weights[0],weights[0]]]),states[0])
        self.assertEqual(batch.heuristic.shape,(2,2))

    def test_block_effects_are_exact_without_enumeration(self):
        for n in [3,4,5,6]:
            objects=[f'b{i}' for i in range(n)];actions=blocks.actions(objects)
            predicates=sorted(set().union(*(a.pre|a.add|a.delete for a in actions)))
            layer=blocksworld_layer(dict(objects=objects,grounded_predicates=predicates,goal_predicates=['on b0 b1']))
            self.assertTrue(torch.equal(layer.fixed_effect_matrix,layer.action_effect_matrix))
            self.assertEqual(layer.uncertain_add_matrix.count_nonzero(),0)
            self.assertEqual(layer.uncertain_delete_matrix.count_nonzero(),0)

    def test_complete_block_goal_bound_and_dtype(self):
        for n in [3,4,5,6]:
            objects=[f'b{i}' for i in range(n)];actions=blocks.actions(objects)
            predicates=sorted(set().union(*(a.pre|a.add|a.delete for a in actions)))
            goal=['handempty',*[f'{p} {x}' for x in objects for p in ['clear','ontable']]]
            layer=blocksworld_layer(dict(objects=objects,grounded_predicates=predicates,goal_predicates=goal))
            w=torch.linspace(-3.,2.,len(predicates),dtype=torch.float64,requires_grad=True)
            goal_state=torch.tensor([[float(p in goal) for p in predicates]],dtype=torch.float64)
            out=layer(w,goal_state)
            self.assertAlmostEqual(out.goal_lower_bound.item(),(goal_state@out.weights).item())
            self.assertAlmostEqual(out.heuristic.item(),0)
        layer=self.simple().to(dtype=torch.float32)
        out=layer(torch.tensor([-.2,.3],requires_grad=True),torch.eye(2),torch.tensor([1.,0.]))
        self.assertEqual(out.heuristic.dtype,torch.float32)
        self.assertTrue(torch.isfinite(out.mse))

    def test_invalid_inputs_and_empty_actions(self):
        with self.assertRaises(ValueError):PotentialConstraintLayer(['p'],[],['missing'])
        with self.assertRaises(ValueError):PotentialConstraintLayer(['p'],[],['p'],['p'])
        with self.assertRaises(ValueError):PotentialConstraintLayer(['p'],[],[],action_costs=[0])
        with self.assertRaises(ValueError):self.simple()(torch.tensor([float('nan'),0.],dtype=torch.float64),torch.eye(2))
        with self.assertRaises(ValueError):self.simple()(torch.zeros(3,dtype=torch.float64),torch.eye(2))
        with self.assertRaises(ValueError):self.simple()(torch.zeros(2,dtype=torch.float64),torch.tensor([[.5,0.]]))

if __name__=='__main__':unittest.main()
