# Upstream Sokoban generator

Source: https://github.com/AI-Planning/pddl-generators/tree/main/sokoban/random
Pinned upstream revision: `e6277fbd0b516e345c06f21be9816af63ab816c2`.

`sokoban-generator-typed.cpp` is upstream's typed IPC random generator, retaining its copyright and GNU GPL version 2-or-later notice. A copy of GPL-2 is included in `COPYING`.

One local correctness patch changes `generate_random(0,candidate_position_ids.size())` to `generate_random(0,candidate_position_ids.size()-1)`, because the helper uses inclusive endpoints. Other upstream limitations are handled by isolated subprocess timeouts and rejection logging. The source is compiled locally with `g++ -O2`; the binary lives in the dataset output directory.

`sokoban-typed.pddl` is the unmodified upstream typed domain, retained as a reference. The new adapter uses its adjacency/clear/walk/push modeling, with an explicitly named `sokoban` domain, implicit unit costs, and interchangeable boxes represented by `box-at`. This makes the goal “all targets occupied” rather than assigning a particular named box to each goal.

The upstream program constrains box counts (in particular only one box for size six), fixes goals along an edge, and does not directly provide the requested diversity. We run it with one box to obtain board seeds, perturb wall geometry, sample new goals, and construct initial states by inverse walking/pulling. Replaying the inverse sequence with legal forward actions certifies solvability before labeling. The resulting puzzles are extensions of the upstream boards, not claims about the original generator's distribution.
