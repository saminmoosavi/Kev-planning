"""Read-only artifact validation with independent compact graph recomputation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .sokoban import Board,DOMAIN,layout_key,layout_split


def validate(root):
    seen=set();specs=set();groups=defaultdict(set);samples=invalid=duplicates=mismatch=0;dead=reachable=0
    for split in ['train','validation','test']:
        for line in (root/(split+'.jsonl')).read_text().splitlines():
            r=json.loads(line);pid=r['problem_id'];meta=r['sokoban'];n=meta['n'];board=Board(n,tuple(meta['floors']),tuple(meta['goals']))
            initial=(meta['initial'][0],tuple(meta['initial'][1]));spec=(n,board.floors,board.goals,initial)
            assert pid not in seen and spec not in specs
            seen.add(pid);specs.add(spec)
            key=layout_key(n,board.floors);assert key==meta['layout_key'] and layout_split(key)==split
            groups[split].add(key)
            assert r==json.loads((root/'records'/(pid+'.json')).read_text())
            assert r['domain_pddl']==DOMAIN and r['problem_pddl']==board.problem(pid,initial)
            assert r['initial_state']==sorted(board.atoms(initial))
            assert r['goal_predicates']==sorted('box-at '+board.name(x) for x in board.goals)
            assert r['grounded_predicates']==board.predicates()
            plan=json.loads((root/'plans'/(pid+'.json')).read_text())
            assert len(plan['actions'])==plan['cost']==r['optimal_cost']
            board.replay(initial,plan['actions'])
            features=[tuple(s['predicates']) for s in r['sampled_states']]
            duplicates+=len(features)-len(set(features));assert 0<len(features)<=50
            if meta['graph_complete']:
                edges,distances=board.enumerate(initial,max(1,meta['reachable_states']+1))
                assert len(edges)==meta['reachable_states'] and len(distances)==meta['solvable_states']
                assert distances[initial]==r['optimal_cost']
                dead_states=set(edges)-set(distances)
                sidecar=json.loads((root/'deadlocks'/(pid+'.json')).read_text())
                assert {(s[0],tuple(s[1])) for s in sidecar['unsolvable_states']}==dead_states
                reachable+=len(edges);dead+=len(dead_states)
            else:distances=None
            locations={board.name(x):x for x in board.floors}
            for sample in r['sampled_states']:
                atomset=set(sample['predicates'])
                robot=[locations[a.split()[1]] for a in atomset if a.startswith('at-robot ')]
                boxes=tuple(sorted(locations[a.split()[1]] for a in atomset if a.startswith('box-at ')))
                state=(robot[0],boxes) if len(robot)==1 else None
                if state is None or not board.valid(state) or atomset!=board.atoms(state):invalid+=1;continue
                cost=sample['optimal_cost_to_go'];assert type(cost)==int and cost>=0
                assert (cost==0)==board.goal(state)
                if distances is not None:mismatch+=distances.get(state)!=cost
                samples+=1
    overlap={a+'/'+b:len(groups[a]&groups[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    assert invalid==duplicates==mismatch==0 and not any(overlap.values())
    return dict(problems=len(seen),samples=samples,invalid_states=invalid,duplicate_states=duplicates,bfs_label_mismatches=mismatch,
                layout_overlaps=overlap,reachable_states=reachable,deadlock_states=dead,deadlock_frequency=dead/reachable if reachable else None)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('dataset',type=Path)
    print(json.dumps(validate(parser.parse_args().dataset),indent=2))
