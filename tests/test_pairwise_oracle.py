import importlib.util
import unittest
HAVE=all(importlib.util.find_spec(x) for x in ['numpy','scipy'])
if HAVE:
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix,hstack,vstack
    from planning_dataset.sokoban import Board,DOMAIN
    from planning_dataset.pairwise_oracle import feature_spec,feature_matrix,full_graph,solve_model

@unittest.skipUnless(HAVE,'Install scientific oracle dependencies')
class PairwiseOracleTests(unittest.TestCase):
    def record(self,k=2):
        board=Board(3,(0,1,2,3,4,5),(2,) if k==1 else (2,5))
        initial=(0,(1,)) if k==1 else (0,(1,5))
        edges,dist=board.enumerate(initial)
        samples=[dict(predicates=sorted(board.atoms(s)),optimal_cost_to_go=int(d)) for s,d in dist.items()]
        return dict(problem_id='pair-test',domain_pddl=DOMAIN,problem_pddl=board.problem('pair-test',initial),
            grounded_predicates=board.predicates(),initial_state=sorted(board.atoms(initial)),goal_predicates=['box-at '+board.name(x) for x in board.goals],
            optimal_cost=dist[initial],sampled_states=samples,sokoban=dict(n=3,boxes=k,floors=list(board.floors),goals=list(board.goals),initial=[initial[0],list(initial[1])]))

    def test_redundancy_reduction_preserves_full_quadratic_span(self):
        graph=full_graph(self.record());r=graph['robot'];boxes=graph['boxes'];floor=graph['board'].floors
        R=np.asarray([[int(x==cell) for cell in floor] for x in r])
        B=np.asarray([[int(cell in occupied) for cell in floor] for occupied in boxes])
        raw=np.hstack([R,B,1-B])
        full=np.column_stack([raw,*[raw[:,i]*raw[:,j] for i in range(raw.shape[1]) for j in range(i+1,raw.shape[1])]])
        reduced=feature_matrix(r,boxes,feature_spec(graph['board'],'full_pairwise')).toarray()
        self.assertEqual(np.linalg.matrix_rank(full),np.linalg.matrix_rank(reduced))
        self.assertEqual(np.linalg.matrix_rank(np.column_stack([full,reduced])),np.linalg.matrix_rank(full))
        for mode in ['robot_box','box_box']:
            spec=feature_spec(graph['board'],mode);X=feature_matrix(r,boxes,spec).toarray()
            pairs=[R[:,i]*B[:,j] for i in range(len(floor)) for j in range(len(floor))] if mode=='robot_box' else [B[:,i]*B[:,j] for i in range(len(floor)) for j in range(i+1,len(floor))]
            original=np.column_stack([raw,*pairs])
            self.assertEqual(np.linalg.matrix_rank(original),np.linalg.matrix_rank(X))

    def test_one_box_box_box_features_vanish(self):
        graph=full_graph(self.record(1));board=graph['board']
        self.assertEqual(feature_spec(board,'box_box')['box_box_weights'],0)
        self.assertEqual(feature_spec(board,'linear')['total_weights'],feature_spec(board,'box_box')['total_weights'])

    def test_context_dependent_push_deltas(self):
        board=Board(3,(0,1,2,3,4,5),(2,5));spec=feature_spec(board,'full_pairwise')
        robot=np.asarray([0,1,0,1]);boxes=np.asarray([[1,3],[2,3],[1,4],[2,4]])
        X=feature_matrix(robot,boxes,spec).toarray()
        self.assertFalse(np.array_equal(X[1]-X[0],X[3]-X[2]))
        # Each product is independently checked against its two predicate values.
        offset=spec['linear_weights']
        for row,(r,occupied) in enumerate(zip(robot,boxes)):
            for j,(a,b) in enumerate(spec['robot_box_pairs']):self.assertEqual(X[row,offset+j],int(r==a and b in occupied))

    def test_all_legal_graph_and_exact_lp(self):
        graph=full_graph(self.record())
        self.assertEqual(len(graph['dist']),60)
        self.assertGreater(np.sum(graph['dist']<0),0)
        self.assertTrue(np.any(graph['dist'][graph['target']]<0))
        result=solve_model(graph,'full_pairwise',time_limit=20)
        self.assertTrue(result['full_lp_optimality_certified'])
        self.assertTrue(all(result['checks'][k]==0 for k in ['consistency_violations','raw_consistency_violations','admissibility_violations','goal_zero_violations','lp_constraint_violations']))
        X=feature_matrix(graph['robot'],graph['boxes'],feature_spec(graph['board'],'full_pairwise'))
        delta=X[graph['target']]-X[graph['source']];goal=X[graph['goal_ids']]
        A=vstack([hstack([delta,csr_matrix((len(graph['source']),1))]),hstack([-goal,csr_matrix(np.ones((len(graph['goal_ids']),1)))])],format='csr')
        c=np.r_[np.asarray(X[graph['sampled']].mean(axis=0)).ravel(),-1]
        direct=linprog(c,A_ub=A,b_ub=np.r_[np.ones(len(graph['source'])),np.zeros(len(graph['goal_ids']))],bounds=[(None,None)]*len(c),method='highs')
        self.assertTrue(direct.success);self.assertAlmostEqual(result['objective'],-direct.fun)
        self.assertEqual(result['metrics']['states'],len(graph['labels']))

    def test_three_box_robust_lp_matches_explicit_edges(self):
        record=self.record();board=Board(3,(0,1,2,3,4,5),(2,4,5));initial=(0,(1,4,5))
        _,dist=board.enumerate(initial)
        record.update(problem_pddl=board.problem('pair-test',initial),optimal_cost=dist[initial],
            sampled_states=[dict(predicates=sorted(board.atoms(s)),optimal_cost_to_go=int(d)) for s,d in dist.items()],
            sokoban=dict(n=3,boxes=3,floors=list(board.floors),goals=list(board.goals),initial=[0,[1,4,5]]))
        graph=full_graph(record)
        for mode in ['linear','robot_box','box_box','full_pairwise']:
            result=solve_model(graph,mode,time_limit=20)
            X=feature_matrix(graph['robot'],graph['boxes'],feature_spec(board,mode))
            delta=X[graph['target']]-X[graph['source']];goal=X[graph['goal_ids']]
            A=vstack([hstack([delta,csr_matrix((len(graph['source']),1))]),hstack([-goal,csr_matrix(np.ones((len(graph['goal_ids']),1)))])],format='csr')
            c=np.r_[np.asarray(X[graph['sampled']].mean(axis=0)).ravel(),-1]
            direct=linprog(c,A_ub=A,b_ub=np.r_[np.ones(len(graph['source'])),np.zeros(len(graph['goal_ids']))],bounds=[(None,None)]*len(c),method='highs')
            self.assertTrue(direct.success);self.assertAlmostEqual(result['objective'],-direct.fun)

    def test_invalid_label_rejected(self):
        record=self.record();record['sampled_states'][0]['optimal_cost_to_go']+=1
        with self.assertRaisesRegex(ValueError,'label'):full_graph(record)

if __name__=='__main__':unittest.main()
