import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from planning_dataset.constraints import PotentialConstraintLayer, blocksworld_layer
from planning_dataset.model import Action, reverse_bfs
from planning_dataset import blocks
from planning_dataset.potential_training import (Problem, load_split, features, potential_loss,
    MockPotentialModel, KevPotentialModel, LEVELS, balanced_subset, evaluate_problem, save_checkpoint, restore_checkpoint)

ROOT = Path(__file__).resolve().parents[1] / 'blocksworld-repair-v1'


class PotentialTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_split(ROOT, 'train')
        cls.validation = load_split(ROOT, 'validation')

    def test_release_splits_and_balanced_subsets(self):
        self.assertEqual((len(self.train), len(self.validation)), (800, 100))
        self.assertFalse({p.record['problem_id'] for p in self.train} & {p.record['problem_id'] for p in self.validation})
        for n in (10, 100):
            selected = balanced_subset(self.train, n)
            self.assertEqual(len(selected), n)
            self.assertEqual(len({p.record['problem_id'] for p in selected}), n)
            self.assertEqual({len(p.record['objects']) for p in selected}, {len(p.record['objects']) for p in self.train})
        with self.assertRaises(ValueError): load_split(ROOT, 'test')

    def test_all_orderings_features_and_ragged(self):
        sizes = set()
        model = MockPotentialModel()
        for p in self.train + self.validation:
            x = features(p.states, p.predicates)
            self.assertEqual(x.dtype, torch.float64)
            self.assertEqual(x.shape, (len(p.states), len(p.predicates)))
            for state, row in zip(p.states, x):
                self.assertEqual({a for a, v in zip(p.predicates, row) if v}, set(state))
            self.assertEqual(model(p).shape, (len(p.predicates),))
            sizes.add(len(p.predicates))
        self.assertGreater(len(sizes), 1)
        p = self.train[0]
        r = copy.deepcopy(p.record)
        r['grounded_predicates'].reverse()
        q = Problem.from_record(r, 'train')
        w = torch.randn(len(p.predicates), dtype=torch.float64)
        a = blocksworld_layer(p.record)(w, features(p.states,p.predicates)).heuristic
        b = blocksworld_layer(q.record)(w.flip(0), features(q.states,q.predicates)).heuristic
        torch.testing.assert_close(a,b)

    def test_reject_bad_labels_and_predicates(self):
        for mutate in (lambda r: r['sampled_states'][0].update(label_method='timeout'),
                       lambda r: r['sampled_states'][0].update(optimal_cost_to_go=-1),
                       lambda r: r['grounded_predicates'].append('bad'),
                       lambda r: r.update(split='test'),
                       lambda r: r.update(training_eligible=False)):
            r = copy.deepcopy(self.train[0].record)
            mutate(r)
            with self.assertRaises(ValueError): Problem.from_record(r, 'train')
        with self.assertRaises(ValueError): features([{'bad'}], ['p'])

    def simple(self, w):
        layer = PotentialConstraintLayer(['p','q'], [Action('a',frozenset(['p']),frozenset(['q']),frozenset(['p']))], ['q'], complete_goal=True)
        return layer(w, torch.eye(2, dtype=torch.float64))

    def test_auxiliary_unblocks_negative_raw(self):
        w = torch.tensor([.2,-.3],dtype=torch.float64,requires_grad=True)
        out = self.simple(w)
        labels = torch.tensor([1.,0.],dtype=torch.float64)
        total, primary, auxiliary = potential_loss(out,labels)
        self.assertLess(out.raw_heuristic[0],0)
        self.assertAlmostEqual(primary.item(), .5)
        self.assertAlmostEqual(auxiliary.item(), 2.25)
        self.assertAlmostEqual(total.item(), .725)
        grad = torch.autograd.grad(primary,w,retain_graph=True)[0]
        self.assertEqual(grad.abs().sum(),0)
        total.backward()
        self.assertGreater(w.grad.abs().sum(),0)
        self.assertGreater(w.grad[0],0)
        self.assertLess(w.grad[1],0)

    def test_all_goal_auxiliary_and_zero_initialization(self):
        w = torch.zeros(2,dtype=torch.float64,requires_grad=True)
        out = self.simple(w)
        total, primary, auxiliary = potential_loss(out,torch.zeros(2,dtype=torch.float64))
        self.assertEqual(auxiliary.item(),0)
        self.assertTrue(auxiliary.requires_grad)
        total.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        model = MockPotentialModel()
        self.assertEqual(model(self.train[0]).abs().sum(),0)
        loss,_ = evaluate_problem(model,self.train[0])
        loss.backward()
        self.assertGreater(model.logits.grad.abs().sum(),0)

    def test_end_to_end_update_problem_macro_and_checkpoint(self):
        model = MockPotentialModel()
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        sched = torch.optim.lr_scheduler.StepLR(opt,step_size=1)
        before = model.logits.detach().clone()
        losses = [evaluate_problem(model,p)[0] for p in [self.train[0],self.train[5]]]
        loss = torch.stack(losses).mean()
        torch.testing.assert_close(loss,(losses[0]+losses[1])/2)
        loss.backward()
        self.assertTrue(torch.isfinite(model.logits.grad).all())
        opt.step();sched.step()
        self.assertFalse(torch.equal(before,model.logits))
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(d,model,opt,sched,{'epoch':1},{'mock':True})
            other = MockPotentialModel()
            other_opt = torch.optim.AdamW(other.parameters(),lr=.01)
            other_sched = torch.optim.lr_scheduler.StepLR(other_opt,step_size=1)
            state = restore_checkpoint(d,other,other_opt,other_sched)
            torch.testing.assert_close(model.logits,other.logits)
            self.assertEqual(state['progress']['epoch'],1)
            self.assertEqual(sched.state_dict(),other_sched.state_dict())
            for m,o,s in [(model,opt,sched),(other,other_opt,other_sched)]:
                o.zero_grad(); evaluate_problem(m,self.train[0])[0].backward();o.step();s.step()
            torch.testing.assert_close(model.logits,other.logits)

    def test_exhaustive_small_guarantees(self):
        # Enumeration is confined to independent tests, never training/inference.
        for n in (2,3):
            objects = [f'b{i}' for i in range(n)]
            actions = blocks.actions(objects)
            predicates = sorted(set().union(*(a.pre|a.add|a.delete for a in actions)))
            initial = frozenset({'handempty'}|{f'{p} {x}' for p in ('clear','ontable') for x in objects})
            for goal in [frozenset(['on b0 b1']), initial]:
                distances = reverse_bfs(initial,goal,actions)
                states = list(distances)
                record = dict(objects=objects,grounded_predicates=predicates,goal_predicates=sorted(goal))
                layer = blocksworld_layer(record)
                for seed in range(5):
                    torch.manual_seed(seed)
                    w = torch.randn(len(predicates),dtype=torch.float64)*10
                    h = layer(w,features(states,predicates)).heuristic
                    hs = dict(zip(states,h.tolist()))
                    for state, y in distances.items():
                        self.assertLessEqual(hs[state],y+1e-7)
                        if y==0: self.assertLessEqual(hs[state],1e-7)
                        for a in actions:
                            if a.pre<=state:self.assertLessEqual(hs[state],1+hs[a.apply(state)]+1e-7)

    def test_state_duplication_does_not_reweight_problems(self):
        p, q = self.train[0], self.train[5]
        duplicate = Problem(p.record, p.predicates, p.states * 7, p.labels.repeat(7))
        gradients = []
        for first in (p, duplicate):
            model = MockPotentialModel()
            loss = (evaluate_problem(model, first)[0] + evaluate_problem(model, q)[0]) / 2
            loss.backward()
            gradients.append(model.logits.grad)
        torch.testing.assert_close(*gradients)

    def test_trainer_best_selection_early_stop_and_resume(self):
        from train_potential import run
        config = json.loads((ROOT.parent / 'configs/potential/mock.yaml').read_text())
        config['train'].update(epochs=4, patience=1, min_delta=1e9)
        with tempfile.TemporaryDirectory() as d:
            config['output'] = d
            with patch('builtins.print'):
                run(config, mock=True)
            best = torch.load(Path(d)/'best/training.pt', weights_only=False)
            last = torch.load(Path(d)/'last/training.pt', weights_only=False)
            self.assertEqual(best['progress']['epoch'], 1)
            self.assertEqual(last['progress']['epoch'], 2)
            self.assertEqual(last['progress']['bad_epochs'], 1)
            # Resume also enforces the same configuration and scheduler state.
            with patch('builtins.print'):
                run(config, mock=True, resume=Path(d)/'last')
            resumed = torch.load(Path(d)/'last/training.pt', weights_only=False)
            self.assertGreater(resumed['progress']['step'], last['progress']['step'])

    def test_overfit_cadence_subset_timers_and_checkpoints(self):
        from train_potential import run
        from planning_dataset.potential_training import evaluate_problem as real_evaluate, save_checkpoint as real_save
        config = json.loads((ROOT.parent/'configs/potential/overfit.yaml').read_text())
        config['train'].update(epochs=12, lr=.001)
        evaluations = []
        saves = []
        logs = []
        def evaluate(model, problem, weight):
            if not model.training:
                evaluations.append(problem.record['problem_id'])
            return real_evaluate(model, problem, weight)
        def save(path, model, opt, sched, progress, c):
            saves.append(progress['epoch'])
            return real_save(path, model, opt, sched, progress, c)
        with tempfile.TemporaryDirectory() as d:
            config['output'] = d
            with patch('train_potential.evaluate_problem', side_effect=evaluate), patch('train_potential.save_checkpoint', side_effect=save), patch('builtins.print'):
                run(config, mock=True)
            logs = [json.loads(line) for line in (Path(d)/'metrics.jsonl').read_text().splitlines()]
            expected = [p.record['problem_id'] for p in balanced_subset(self.train,10)]
            self.assertEqual(evaluations, expected*4)  # initial, epochs 5/10/12
            self.assertEqual(set(saves), {10,12})
            ev = [r for r in logs if r['phase']=='overfit_evaluation']
            self.assertEqual([r['epoch'] for r in ev], [5,10,12])
            self.assertTrue(all(r['evaluation_problems']==10 and r['evaluation_split']=='train' and r['evaluation_seconds']>0 for r in ev))
            self.assertEqual(len([r for r in logs if r['phase']=='train']),120)
            self.assertEqual(len([r for r in logs if r['phase']=='train_epoch' and r['training_seconds']>0]),12)

    def test_legacy_overfit_resume_replans_scheduler(self):
        from train_potential import run, overfit_resume_compatible
        config = json.loads((ROOT.parent/'configs/potential/overfit.yaml').read_text())
        config['train'].update(epochs=12, lr=.001)
        old = copy.deepcopy(config)
        old['train']['accum'] = 8
        for key in ('evaluation_split','eval_every_epochs','checkpoint_every_epochs','max_state'):
            old['train'].pop(key,None)
        self.assertTrue(overfit_resume_compatible(old,config))
        incompatible = copy.deepcopy(config)
        incompatible['train']['seed'] = 42
        self.assertFalse(overfit_resume_compatible(old,incompatible))
        with tempfile.TemporaryDirectory() as d:
            old['output'] = str(Path(d)/'legacy')
            config['output'] = str(Path(d)/'updated')
            model = MockPotentialModel()
            opt = torch.optim.AdamW(model.parameters(),lr=.001)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=24)
            for _ in range(2):
                opt.zero_grad();evaluate_problem(model,self.train[0])[0].backward();opt.step();sched.step()
            save_checkpoint(old['output'], model,opt,sched,dict(epoch=1,step=2,best=1.,bad_epochs=0),old)
            with patch('builtins.print'):
                run(config,mock=True,resume=old['output'])
            state = torch.load(Path(config['output'])/'last/training.pt',weights_only=False)
            self.assertEqual(state['progress']['epoch'],12)
            self.assertEqual(state['progress']['step'],112)
            self.assertEqual(state['scheduler']['total_steps'],110)
            logs = [json.loads(line) for line in (Path(config['output'])/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(next(r['epoch'] for r in logs if r['phase']=='train'),2)

    def test_kev_wrapper_uses_ordered_differentiable_forward(self):
        # Test the wrapper contract without importing KEV or downloading anything.
        class FakeKev(torch.nn.Module):
            def __init__(self):
                super().__init__();self.z=torch.nn.Parameter(torch.randn(len(LEVELS)))
            def encode(self,tok,rec,strict=False,**limits):
                self.rec=rec;self.strict=strict;self.limits=limits
                return rec
            def forward(self,enc): return [self.z for _ in enc['questions']]
            def probs(self,*a): raise AssertionError('Inference path forbidden')
        m = KevPotentialModel.__new__(KevPotentialModel)
        torch.nn.Module.__init__(m)
        m.kev=FakeKev();m.tokenizer=None;m.encodings={}
        m.encode_limits={'max_state':2048,'max_branch':2688}
        p=self.train[0]
        w=m(p)
        self.assertTrue(w.requires_grad)
        self.assertTrue(m.kev.strict)
        self.assertEqual(m.kev.limits, {'max_state':2048,'max_branch':2688})
        self.assertIn(p.record['domain_pddl'],m.kev.rec['state'])
        for pred,q in zip(p.predicates,m.kev.rec['questions']):self.assertIn('('+pred+')',q['instr'])
        w.sum().backward()
        self.assertGreater(m.kev.z.grad.abs().sum(),0)

if __name__=='__main__': unittest.main()
