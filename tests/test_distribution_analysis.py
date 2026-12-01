import unittest
from experiments.dataset_distribution import BlockRenamingRegistry,bw_structure,spatial_keys,transforms,aggregate,leakage


class DistributionAnalysisTests(unittest.TestCase):
    def test_exact_block_renaming_preserves_state_and_partial_goal(self):
        registry=BlockRenamingRegistry()
        objects=['a','b','c'];state={'handempty','ontable a','on b a','ontable c','clear b','clear c'};goal={'on a c','clear b'}
        rename={'a':'z','b':'x','c':'y'}
        convert=lambda atoms:{' '.join([p.split()[0]]+[rename[x] for x in p.split()[1:]]) for p in atoms}
        first=registry.identify(objects,state,goal)
        self.assertEqual(first,registry.identify(['x','y','z'],convert(state),convert(goal)))
        self.assertNotEqual(first,registry.identify(objects,state,{'on a c','clear a'}))

    def test_partial_goal_does_not_invent_final_towers(self):
        objects=['a','b','c'];initial={'handempty','ontable a','ontable b','ontable c','clear a','clear b','clear c'}
        info=bw_structure(objects,initial,{'on a b'})
        self.assertFalse(info['complete_goal']);self.assertIsNone(info['goal_towers'])
        self.assertEqual(info['misplaced_blocks'],1);self.assertEqual(info['support_unconstrained_blocks'],2)
        self.assertEqual(info['goal_max_specified_chain_length'],2)

    def test_sokoban_d4_and_translation_equivalence(self):
        floors=(6,7,8,11,12,13);first=spatial_keys(5,floors,(12,),6,(7,))
        for mapping in transforms(5):
            current=spatial_keys(5,tuple(mapping[x] for x in floors),(mapping[12],),mapping[6],(mapping[7],))
            self.assertEqual(first['problem_d4'],current['problem_d4'])
            self.assertEqual(first['problem_lattice'],current['problem_lattice'])
        shifted=spatial_keys(5,tuple(x+4 for x in floors),(16,),10,(11,))
        self.assertEqual(first['problem_lattice'],shifted['problem_lattice'])
        self.assertNotEqual(first['problem_d4'],shifted['problem_d4'])
        self.assertNotEqual(first['problem_lattice'],spatial_keys(5,floors,(8,),6,(7,))['problem_lattice'])

    def test_source_fractional_credit_does_not_double_count(self):
        problem=dict(domain='blocksworld',cohort='fixture',size='3',split='train',problem_id='p',grounded_predicates=3,
                     grounded_actions=2,complete_goal=True,partial_goal=False,optimal_plan_length=2)
        initial={'handempty','ontable a','ontable b','ontable c','clear a','clear b','clear c'}
        problem.update(bw_structure(['a','b','c'],initial,initial))
        base=dict(domain='blocksworld',cohort='fixture',size='3',split='train',initial_optimal_cost=2,
                  on_saved_optimal_trajectory=True,cost_exceeds_initial=False)
        samples=[dict(base,cost_to_go=0,normalized_cost_to_go=0,is_goal=True,sources='optimal+random',source_count=2),
                 dict(base,cost_to_go=2,normalized_cost_to_go=1,is_goal=False,sources='random',source_count=1)]
        table=aggregate([problem],samples)['source_composition']
        rows=[r for r in table if r['size']=='all' and r['split']=='all']
        self.assertAlmostEqual(sum(r['fractional_credit_fraction'] for r in rows),1)
        self.assertEqual(next(r for r in rows if r['source']=='random')['membership_fraction'],1)
        self.assertEqual(next(r for r in rows if r['source']=='random')['fractional_credit_fraction'],.75)

    def test_same_state_different_goals_is_not_state_goal_leakage(self):
        base=dict(domain='blocksworld',cohort='fixture',size='3',state_named_key='s',state_equivalent_key='s',state_d4_key=None,
                  state_goal_d4_key=None,sample_index=0,cost_to_go=2)
        samples=[dict(base,problem_id='a',split='train',state_goal_named_key='g1',state_goal_equivalent_key='g1'),
                 dict(base,problem_id='b',split='test',state_goal_named_key='g2',state_goal_equivalent_key='g2')]
        _,cross,conflicts,_=leakage([],samples)
        row=lambda entity:next(r for r in cross if r['entity']==entity and r['size']=='all' and r['equivalence']=='named' and r['left_split']=='train' and r['right_split']=='test')
        self.assertEqual(row('state')['shared_classes'],1)
        self.assertEqual(row('state_goal')['shared_classes'],0)
        self.assertFalse(conflicts)


class DistributionArtifactTests(unittest.TestCase):
    def test_size_order_handles_box_suffix_before_x(self):
        from experiments.dataset_distribution_plots import size_order
        self.assertEqual(size_order([{'size':s} for s in ['6x6-3box','5x5-2box','6x6-2box','5x5-1box']]),
                         ['5x5-1box','5x5-2box','6x6-2box','6x6-3box'])
        self.assertEqual(size_order([{'size':s} for s in ['17','8','12','10','15']]),['8','10','12','15','17'])

    def test_report_csv_round_trip_preserves_metadata_types(self):
        import tempfile
        from pathlib import Path
        from experiments.dataset_distribution import write_csv
        from experiments.dataset_distribution_report import load_csv_rows
        row=dict(cohort='sokoban',size='5x5-2box',split='train',is_goal=True,cost_to_go=0,
                 normalized_cost_to_go=.5,goal_towers=None,initial_tower_heights=[1,2],state_named_key='123456')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'rows.csv';write_csv(path,[row]);loaded=load_csv_rows(path)
        self.assertEqual(loaded,[row])


if __name__=='__main__':unittest.main()
