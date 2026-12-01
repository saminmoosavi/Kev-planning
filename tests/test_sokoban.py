import random
import unittest
from planning_dataset.sokoban import Board,GraphLimit,layout_key,layout_split,transformed,reverse_construct

class SokobanTests(unittest.TestCase):
    def setUp(self):self.board=Board(5,tuple(range(25)),(12,))
    def test_walk_push_and_unit_distances(self):
        initial=(10,(11,));edges,dist=self.board.enumerate(initial)
        self.assertEqual(dist[initial],1)
        self.assertEqual(dist[(11,(12,))],0)
        self.assertTrue(all(dist[s]==0 for s in edges if self.board.goal(s)))
        self.assertNotIn((1,(0,)),dist) # Off-goal corner, cannot ever push out.
        for s,cost in dist.items():
            self.assertTrue(self.board.valid(s))
            if cost:self.assertEqual(cost,1+min(dist[t] for _,t in edges[s] if t in dist))
        with self.assertRaises(GraphLimit):self.board.enumerate(initial,1)

    def test_multi_source_goals_and_trapped_box(self):
        edges,dist=self.board.enumerate((10,(11,)))
        self.assertGreater(sum(self.board.goal(s) for s in edges),1)
        self.assertIn(0,self.board.static_dead_cells())
        self.assertNotIn(12,self.board.static_dead_cells())
        self.assertTrue(self.board.static_dead((1,(0,))))

    def test_reverse_construction_witness(self):
        for k in [1,2,3]:
            board=Board(6,tuple(range(36)),tuple(range(14,14+k)))
            for seed in range(8):
                initial,witness,pulls=reverse_construct(board,board.goals,random.Random(seed),100)
                self.assertTrue(board.valid(initial))
                self.assertTrue(board.goal(board.replay(initial,witness)[-1]))

    def test_layout_symmetry_split(self):
        floors=[0,1,2,3,6,7,11,12,13,14,18,19,23]
        key=layout_key(5,floors)
        for k in range(8):
            other=layout_key(5,transformed(floors,5,k))
            self.assertEqual(key,other);self.assertEqual(layout_split(key),layout_split(other))
        self.assertNotEqual(key,layout_key(5,floors+[24]))

    def test_state_predicates_and_invalid_states(self):
        state=(10,(11,))
        atoms=self.board.atoms(state)
        self.assertIn('clear f2-0f',atoms) # Robot cell is clear: no box there.
        self.assertNotIn('clear f2-1f',atoms)
        self.assertFalse(self.board.valid((11,(11,))))
        self.assertFalse(self.board.valid((10,(11,11))))
        with self.assertRaises(ValueError):self.board.replay(state,['push invalid'])

if __name__=='__main__':unittest.main()
