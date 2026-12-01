import unittest
import numpy as np
from planning_dataset import blocks
from planning_dataset.model import trajectory
from experiments.blocksworld_repair_dataset import graph,goal_data,profile,inverse_plan,large_candidates,isolate_states
from experiments.dataset_distribution import BlockRenamingRegistry


class BlocksworldRepairTests(unittest.TestCase):
    def test_exact_goal_closure_detects_redundant_positive_formulas(self):
        objects=('a','b','c');partial=('on a b','on b c')
        full=('clear a','handempty','on a b','on b c','ontable c')
        d1,c1=goal_data(objects,partial);d2,c2=goal_data(objects,full)
        self.assertEqual(c1,c2);np.testing.assert_array_equal(d1,d2)
        self.assertEqual(len(graph(objects)['states']),22)
        with self.assertRaises(ValueError):graph(tuple(f'b{i}' for i in range(8)))

    def test_inverse_perturbations_provide_applicable_upper_bound_plan(self):
        objects=['a','b','c'];initial=frozenset({'handempty','ontable a','ontable b','ontable c','clear a','clear b','clear c'})
        walk=['pick-up a','stack a b','pick-up c','stack c a']
        states=trajectory(initial,walk,blocks.actions(objects))
        self.assertEqual(trajectory(states[-1],inverse_plan(walk),blocks.actions(objects))[-1],initial)

    def test_shortest_start_plus_remaining_cost_classifies_off_all_optimal_paths(self):
        objects=['a','b','c'];initial=['clear a','clear b','clear c','handempty','ontable a','ontable b','ontable c']
        record=dict(objects=objects,initial_state=initial,goal_predicates=['on a b'],optimal_cost=2)
        g,d,start,excess,closure,masks,targets=profile(record)
        self.assertTrue((excess>=0).all());self.assertTrue((excess>0).any())
        self.assertEqual(excess[g['index'][frozenset(initial)]],0)
        for state in trajectory(frozenset(initial),['pick-up a','stack a b'],g['actions']):self.assertEqual(excess[g['index'][state]],0)

    def test_state_isolation_keeps_initial_anchors_and_removes_only_other_copies(self):
        a=['handempty','ontable a','ontable b','ontable c','clear a','clear b','clear c']
        b=['handempty','ontable a','ontable c','on b a','clear b','clear c']
        common=['handempty','ontable b','ontable c','on a b','clear a','clear c']
        goal=['on c a'];records=[]
        for pid,initial in [('p',a),('q',b)]:
            records.append(dict(problem_id=pid,objects=['a','b','c'],initial_state=sorted(initial),goal_closure_for_isolation=goal,
                sampled_states=[dict(predicates=sorted(initial),optimal_cost_to_go=4),dict(predicates=sorted(common),optimal_cost_to_go=2)]))
        # Choose anchors that are not isomorphic under the fixed goal formula.
        registry=BlockRenamingRegistry()
        self.assertNotEqual(registry.identify(['a','b','c'],a,goal),registry.identify(['a','b','c'],b,goal))
        output,removed,owners=isolate_states(records,{'p':'train','q':'test'},registry)
        keys=[{s['isolation_class'] for s in r['sampled_states']} for r in output]
        self.assertFalse(keys[0]&keys[1]);self.assertEqual(len(removed),1)
        self.assertTrue(all(any(s['predicates']==r['initial_state'] for s in r['sampled_states']) for r in output))

    def test_added_small_states_are_non_goal_and_off_every_optimum(self):
        from experiments.blocksworld_repair_dataset import augment_small
        initial=['clear a','clear b','clear c','handempty','ontable a','ontable b','ontable c']
        record=dict(problem_id='fixture',objects=['a','b','c'],initial_state=initial,goal_predicates=['on a b'],optimal_cost=2,
                    sampled_states=[dict(predicates=initial,optimal_cost_to_go=2,sources=['optimal'],label_method='reverse-bfs')])
        result,stats=augment_small(record,['pick-up a','stack a b'],42)
        added=[v for v in result['sampled_states'] if not v['original_sample']]
        self.assertTrue(added)
        self.assertTrue(all(v['optimal_cost_to_go']>0 and v['repair_metadata']['provably_off_every_optimal_trajectory'] for v in added))

    def test_large_candidates_have_replayed_upper_bounds_without_graphs(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        root=Path('blocksworld-scalability');task=json.loads((root/'manifest.json').read_text())['tasks'][0];pid=task['problem_id']
        lama=json.loads((Path('blocksworld-lama-first/plans')/(pid+'.json')).read_text())['actions']
        optimal=json.loads((root/'plans'/(pid+'.json')).read_text())['actions']
        with patch('experiments.blocksworld_repair_dataset.graph',side_effect=AssertionError('large graph forbidden')):
            candidates=large_candidates(task,lama,optimal,42)
        self.assertEqual(len(candidates),3);self.assertEqual(len({tuple(c['state']) for c in candidates}),3)
        for c in candidates:
            end=trajectory(frozenset(c['state']),c['upper_bound_plan'],blocks.actions(c['objects']))[-1]
            self.assertLessEqual(set(task['goal']),end)
            self.assertEqual(c['constructive_upper_bound'],len(c['upper_bound_plan']))

    def test_timeout_keeps_upper_bound_and_no_exact_label(self):
        import tempfile,time
        from pathlib import Path
        from experiments.blocksworld_repair_dataset import label_large
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'attempts').mkdir();(out/'plans').mkdir()
            fake=out/'fake_fd.py';fake.write_text('import time\ntime.sleep(30)\n')
            c=dict(state_id='state',problem_id='problem',objects=['a','b','c'],source='random_initial_walk',constructive_upper_bound=8)
            start=time.monotonic()
            result=label_large(c,dict(fd=str(fake),state_timeout=1,memory_mib=8192),tmp)
            self.assertLess(time.monotonic()-start,4)
            self.assertEqual(result['status'],'timeout');self.assertIsNone(result['exact_cost_to_go'])
            self.assertEqual(result['solution_upper_bound'],8)

    def test_training_export_removes_proof_features_and_holds_out_validation(self):
        from experiments.blocksworld_repair_dataset import training_export
        r=dict(problem_id='p',domain_pddl='domain',problem_pddl='problem',objects=['a'],grounded_predicates=['p'],
               initial_state=['p'],goal_predicates=['q'],optimal_cost=1,split='validation',
               sampled_states=[dict(predicates=['p'],optimal_cost_to_go=1,sources=['random'],label_method='reverse-bfs',
                    trace_from_initial=['hidden'],repair_metadata={'shortest_initial_to_state':999})])
        public=training_export(r)
        self.assertFalse(public['training_eligible'])
        self.assertEqual(set(public['sampled_states'][0]),{'predicates','optimal_cost_to_go','sources','label_method'})
        self.assertEqual(public['sampled_states'][0]['optimal_cost_to_go'],1)
        r['split']='train';self.assertTrue(training_export(r)['training_eligible'])


if __name__=='__main__':unittest.main()
