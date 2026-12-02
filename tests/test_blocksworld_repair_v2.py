import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
from planning_dataset import blocks
from planning_dataset.model import trajectory
from experiments.blocksworld_repair_dataset import graph,goal_data
from experiments.blocksworld_repair_v2 import (goal_closure,TaskFactory,initialize_cache,exact_plan,
    lower_bound,build_problem,validate_records)

FD='/home/samin/autonomy_stack_ros_humble/fast_downward/fast-downward.py'


class RepairV2Tests(unittest.TestCase):
    def test_semantic_closure_matches_small_exact_graph(self):
        objects=('b0','b1','b2')
        states=graph(objects)['states']
        for i,witness in enumerate(states[:12]):
            goal=sorted(witness)[::2]
            actual=goal_closure(objects,goal,witness)
            expected=list(goal_data(objects,tuple(goal))[1])
            self.assertEqual(actual,expected)

    def test_renaming_and_logical_goal_equivalence_isolation(self):
        from experiments.dataset_distribution import BlockRenamingRegistry
        objects=['a','b','c'];witness=['on a b','on b c','ontable c','clear a','handempty']
        closure=goal_closure(objects,['on a b','on b c'],witness)
        registry=BlockRenamingRegistry()
        a=registry.identify(objects,[],closure)
        self.assertEqual(a,registry.identify(objects,[],witness))
        renamed=['on b c','on c a','ontable a','clear b','handempty']
        self.assertEqual(a,registry.identify(objects,[],renamed))

    def test_suffix_cache_reuses_exact_solver_call(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'solver_runs').mkdir();initialize_cache(out)
            db=sqlite3.connect(out/'cache.sqlite')
            objects=['b0','b1','b2']
            initial=frozenset({'handempty',*[f'{p} {x}' for x in objects for p in ('clear','ontable')]})
            task=dict(problem_id='fixture',objects=objects)
            result=exact_plan(task,initial,{'on b0 b1'},dict(fd=FD,timeout=10,memory_mib=512),out,db,'test')
            self.assertEqual(result['cost'],2)
            mid=trajectory(initial,result['plan'],blocks.actions(objects))[1]
            cached=exact_plan(task,mid,{'on b0 b1'},dict(fd=FD,timeout=10,memory_mib=512),out,db,'test')
            self.assertTrue(cached['cache_hit']);self.assertEqual(cached['cost'],1)
            self.assertEqual(len((out/'solver_calls.jsonl').read_text().splitlines()),1)
            db.close()

    def test_timeout_never_enters_exact_cache(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'solver_runs').mkdir();initialize_cache(out)
            fake=out/'slow.py';fake.write_text('import time\ntime.sleep(20)\n')
            db=sqlite3.connect(out/'cache.sqlite')
            objects=['b0','b1','b2'];initial=frozenset({'handempty',*[f'{p} {x}' for x in objects for p in ('clear','ontable')]})
            start=time.monotonic()
            value=exact_plan(dict(problem_id='timeout',objects=objects),initial,{'on b0 b1'},
                dict(fd=str(fake),timeout=.1,memory_mib=512),out,db,'test')
            self.assertIsNone(value);self.assertLess(time.monotonic()-start,3)
            self.assertEqual(db.execute('SELECT count(*) FROM exact').fetchone()[0],0)
            event=json.loads((out/'unresolved_states.jsonl').read_text())
            self.assertTrue(event['timeout']);self.assertIsNone(event['exact_cost'])
            db.close()

    def test_completed_problem_resumes_without_solver(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'records').mkdir()
            expected=dict(problem_id='saved',complete=True)
            (out/'records/saved.json').write_text(json.dumps(expected))
            with patch('experiments.blocksworld_repair_v2.exact_plan',side_effect=AssertionError('Solver must not rerun')):
                self.assertEqual(build_problem({'problem_id':'saved'},{},str(out)),expected)

    def test_v2_loader_and_largest_size_gradients(self):
        import torch
        from planning_dataset.potential_v2_data import load_split,validate_record
        from planning_dataset.potential_training import MockPotentialModel,evaluate_problem
        root=Path('blocksworld-repair-v2')
        if not (root/'release_manifest.json').exists():self.skipTest('Requires completed v2 release')
        train=load_split(root,'train');validation=load_split(root,'validation')
        self.assertEqual((len(train),len(validation)),(1200,150))
        for n in (8,10):
            p=next(p for p in train if len(p.record['objects'])==n)
            self.assertEqual(len(p.predicates),(n+1)**2)
            model=MockPotentialModel()
            loss,stats=evaluate_problem(model,p)
            loss.backward()
            self.assertTrue(torch.isfinite(model.logits.grad).all())
            self.assertGreater(model.logits.grad.abs().sum(),0)
            self.assertEqual(stats['admissibility_violations'],0)
            self.assertEqual(stats['consistency_violations'],0)
            r=json.loads(json.dumps(p.record));r['sampled_states'][0]['label_method']='timeout-upper-bound'
            with self.assertRaises(ValueError):validate_record(r,'train')
        with self.assertRaises(ValueError):load_split(root,'test')

    def test_private_four_gpu_adapter_leaves_original_loader_unchanged(self):
        import train_potential_distributed as trainer
        from planning_dataset.potential_training import load_split
        import train_potential_v2_distributed
        self.assertIs(trainer.load_split,load_split)

    def test_distance_lower_bound_is_sound_on_small_graph(self):
        from experiments.blocksworld_repair_dataset import initial_distances
        objects=('b0','b1','b2');g=graph(objects);initial=g['states'][0]
        exact=initial_distances(objects,tuple(initial))
        for i,s in enumerate(g['states']):self.assertLessEqual(lower_bound(initial,s),exact[i])


if __name__=='__main__':unittest.main()
