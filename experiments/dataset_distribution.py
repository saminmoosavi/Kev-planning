"""Read-only composition, geometry, sampling, leakage and timeout-bias analysis.

Run with .venv-oracle/bin/python -m experiments.dataset_distribution.
Canonical identities use exact graph isomorphism after WL candidate blocking for
Blocksworld, and explicit spatial transforms for Sokoban. No planning or recursive
state-space search is performed; cell BFS only measures geometric distances.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time
import warnings
import numpy as np
import networkx as nx
from scipy.optimize import linear_sum_assignment
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.sokoban import Board, transformed

SPLITS=('train','validation','test')
SOURCES=('optimal','perturbed_optimal','random')
COHORTS={'blocksworld_small':'dataset-1000','blocksworld_large_exact':'blocksworld-scalability','sokoban':'sokoban-1000'}
PALETTE=('#0072B2','#E69F00','#009E73','#CC79A7','#D55E00')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def write_csv(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})


def describe(values):
    x=np.asarray([v for v in values if v is not None and math.isfinite(float(v))],dtype=float)
    if not len(x):return dict(count=0,min=None,mean=None,median=None,std_population=None,q1=None,q3=None,p90=None,p95=None,max=None)
    return dict(count=len(x),min=float(x.min()),mean=float(x.mean()),median=float(np.median(x)),std_population=float(x.std()),
                q1=float(np.quantile(x,.25)),q3=float(np.quantile(x,.75)),p90=float(np.quantile(x,.90)),
                p95=float(np.quantile(x,.95)),max=float(x.max()))


def towers(state,objects):
    atoms=set(state);above={a.split()[2]:a.split()[1] for a in atoms if a.startswith('on ')}
    result=[]
    for x in objects:
        if f'ontable {x}' in atoms:
            tower=[x]
            while tower[-1] in above:
                tower.append(above[tower[-1]])
                if len(tower)>len(objects):raise ValueError('Cyclic tower')
            result.append(tower)
    return result


def bw_structure(objects,initial,goal):
    initial,goal=set(initial),set(goal)
    ts=towers(initial,objects);complete=blocks.valid(frozenset(goal),objects)
    gt=towers(goal,objects) if complete else None
    support=[g for g in goal if g.startswith(('on ','ontable ','holding '))]
    misplaced=len({g.split()[1] for g in support if g not in initial})
    nodes=set();parent={x:x for x in objects}
    def find(x):
        while parent[x]!=x:x=parent[x]
        return x
    for atom in goal:
        part=atom.split()
        if part[0]=='on':
            nodes.update(part[1:]);parent[find(part[1])]=find(part[2])
        elif part[0]=='ontable':nodes.add(part[1])
    fragments=Counter(find(x) for x in nodes)
    return dict(blocks=len(objects),complete_goal=complete,partial_goal=not complete,
        goal_semantics='complete_explicit_arrangement' if complete else 'partial_positive_goal',
        initial_towers=len(ts),initial_max_tower_height=max(map(len,ts),default=0),
        initial_mean_tower_height=float(np.mean(list(map(len,ts)))) if ts else 0,
        initial_tower_heights=sorted(map(len,ts)),goal_towers=len(gt) if gt is not None else None,
        goal_max_tower_height=max(map(len,gt),default=0) if gt is not None else None,
        goal_mean_tower_height=float(np.mean(list(map(len,gt)))) if gt else None,
        goal_tower_heights=sorted(map(len,gt)) if gt is not None else None,
        goal_specified_chain_components=len(fragments),goal_max_specified_chain_length=max(fragments.values(),default=0),
        initially_satisfied_goal_predicates=len(initial&goal),goal_predicate_count=len(goal),
        initially_satisfied_goal_fraction=len(initial&goal)/len(goal),
        misplaced_blocks=misplaced,misplaced_block_fraction=misplaced/len(objects),
        support_constrained_blocks=len({g.split()[1] for g in support}),
        support_unconstrained_blocks=len(objects)-len({g.split()[1] for g in support}))


class BlockRenamingRegistry:
    """WL only blocks candidates; VF2 establishes every equivalence match."""
    def __init__(self):
        self.buckets=defaultdict(list);self.cache={};self.counter=0;self.vf2_comparisons=0
    def identify(self,objects,state,goal):
        state,goal=set(state),set(goal)
        named=digest([sorted(objects),sorted(state),sorted(goal)])
        if named in self.cache:return self.cache[named]
        graph=nx.DiGraph()
        for x in objects:
            color=''.join(str(int(f'{p} {x}' in atoms)) for atoms in (state,goal) for p in ('clear','ontable','holding'))
            graph.add_node(x,color=color)
        for bit,atoms in ((1,state),(2,goal)):
            for atom in atoms:
                parts=atom.split()
                if parts[0]=='on':
                    x,y=parts[1:];old=int(graph[x][y]['relation']) if graph.has_edge(x,y) else 0
                    graph.add_edge(x,y,relation=str(old|bit))
        key=(len(objects),'handempty' in state,'handempty' in goal,
             nx.weisfeiler_lehman_graph_hash(graph,node_attr='color',edge_attr='relation',iterations=3))
        for representative,identity in self.buckets[key]:
            self.vf2_comparisons+=1
            if nx.is_isomorphic(graph,representative,node_match=lambda a,b:a['color']==b['color'],
                                edge_match=lambda a,b:a['relation']==b['relation']):
                self.cache[named]=identity;return identity
        identity=f'bw-iso-{self.counter}';self.counter+=1
        self.buckets[key].append((graph,identity));self.cache[named]=identity
        return identity


@lru_cache(maxsize=8)
def transforms(n):
    # Keep coordinates before sorting so a robot/box identity transforms correctly.
    maps=[]
    for k in range(8):
        current=[]
        for cell in range(n*n):
            r,c=divmod(cell,n)
            if k>=4:c=n-1-c
            for _ in range(k%4):r,c=c,n-1-r
            current.append(r*n+c)
        maps.append(tuple(current))
    return maps


def spatial_keys(n,floors,goals,robot,boxes):
    geometry=[];problem=[];state=[];translated_geometry=[];translated_problem=[];translated_state=[]
    for mapping in transforms(n):
        fs=tuple(sorted(mapping[x] for x in floors));gs=tuple(sorted(mapping[x] for x in goals))
        rs=mapping[robot];bs=tuple(sorted(mapping[x] for x in boxes))
        geometry.append(fs);problem.append((fs,gs,rs,bs));state.append((fs,rs,bs))
        minr=min(x//n for x in fs);minc=min(x%n for x in fs)
        norm=lambda x:(x//n-minr,x%n-minc)
        fn=tuple(sorted(map(norm,fs)));gn=tuple(sorted(map(norm,gs)));bn=tuple(sorted(map(norm,bs)));rn=norm(rs)
        translated_geometry.append(fn);translated_problem.append((fn,gn,rn,bn));translated_state.append((fn,rn,bn))
    return dict(geometry_d4=digest([n,min(geometry)]),geometry_lattice=digest(min(translated_geometry)),
        problem_d4=digest([n,min(problem)]),problem_lattice=digest(min(translated_problem)),
        state_d4=digest([n,min(state)]),state_lattice=digest(min(translated_state)))


def cell_distances(board,start,blocked=()):
    blocked=set(blocked);dist={start:0};queue=deque([start])
    neighbors=defaultdict(list)
    for (source,_),target in board.links.items():neighbors[source].append(target)
    while queue:
        x=queue.popleft()
        for y in neighbors[x]:
            if y not in blocked and y not in dist:dist[y]=dist[x]+1;queue.append(y)
    return dist


def soko_structure(record,board,validation):
    m=record['sokoban'];robot,boxes=m['initial'][0],tuple(m['initial'][1]);n=m['n'];goals=board.goals
    floor_dist=cell_distances(board,robot);walk_dist=cell_distances(board,robot,boxes)
    man=lambda a,b:abs(a//n-b//n)+abs(a%n-b%n)
    matrices=[]
    for geometric in (False,True):
        distance=[cell_distances(board,b) for b in boxes] if geometric else None
        matrix=np.asarray([[distance[i].get(g,float('inf')) if geometric else man(b,g) for g in goals] for i,b in enumerate(boxes)])
        ii,jj=linear_sum_assignment(matrix);matrices.append(float(matrix[ii,jj].sum()))
    approaches=[];push_approaches=[]
    occupied=set(boxes)
    for box in boxes:
        for (origin,direction),dest in board.links.items():
            if dest==box and origin in walk_dist:
                approaches.append(walk_dist[origin])
                after=board.links.get((box,direction))
                if after is not None and after not in occupied:push_approaches.append(walk_dist[origin])
    complete=m['graph_complete'];reachable=m['reachable_states'] if complete else None
    v=validation.get(record['problem_id'])
    if v:
        assert v['label_mismatches']==v['invalid_states']==0
        assert v['reachable_states']==v['solvable_states']+v['deadlock_states']
    return dict(grid_n=n,boxes=m['boxes'],grid_cells=n*n,accessible_floor_cells=len(board.floors),
        obstacles=n*n-len(board.floors),obstacle_fraction=(n*n-len(board.floors))/(n*n),
        initial_robot_reachable_without_pushing=len(walk_dist),floor_geometry_connected=len(floor_dist)==len(board.floors),
        initial_robot_box_manhattan_min=min(man(robot,b) for b in boxes),
        initial_robot_box_manhattan_mean=float(np.mean([man(robot,b) for b in boxes])),
        initial_robot_box_floor_distance_min=min(floor_dist[b] for b in boxes),
        initial_robot_box_floor_distance_mean=float(np.mean([floor_dist[b] for b in boxes])),
        initial_robot_box_approach_distance=min(approaches,default=None),
        initial_robot_valid_push_position_distance=min(push_approaches,default=None),
        initial_box_target_assignment_manhattan=matrices[0],initial_box_target_assignment_floor_distance=matrices[1],
        initial_box_target_assignment_floor_distance_per_box=matrices[1]/len(boxes),
        initial_boxes_on_targets=len(set(boxes)&set(goals)),
        complete_goal=False,partial_goal=True,box_placement_complete=True,
        goal_semantics='all_boxes_targeted_robot_unspecified',goal_predicate_count=len(goals),
        initially_satisfied_goal_predicates=len(set(boxes)&set(goals)),
        initially_satisfied_goal_fraction=len(set(boxes)&set(goals))/len(goals),
        generation_graph_complete=complete,generation_reachable_states=reachable,
        generation_deadlock_states=m['deadlock_states'] if complete else None,
        generation_deadlock_frequency=m['deadlock_states']/reachable if reachable else None,
        generation_static_deadlock_states=m.get('static_deadlock_states') if complete else None,
        generation_dynamic_deadlock_states=m.get('dynamic_deadlock_states') if complete else None,
        audited_reachable_states=v['reachable_states'] if v else None,
        audited_deadlock_states=v['deadlock_states'] if v else None,
        audited_solvable_states=v['solvable_states'] if v else None,
        audited_deadlock_frequency=v['deadlock_states']/v['reachable_states'] if v else None)


def read_validation(root):
    path=root/'sokoban-oracle-results'/'results.jsonl';result={}
    if path.exists():
        for line in path.open():
            r=json.loads(line);result[r['problem_id']]=r['validation']
    return result


def ingest(root):
    problems=[];samples=[];quality=[];registry=BlockRenamingRegistry();validation=read_validation(root)
    for cohort,directory in COHORTS.items():
        source=root/directory
        for split in SPLITS:
            for line in (source/(split+'.jsonl')).open():
                r=json.loads(line);pid=r['problem_id'];soko='sokoban' in r;domain='sokoban' if soko else 'blocksworld'
                size=f"{r['sokoban']['n']}x{r['sokoban']['n']}-{r['sokoban']['boxes']}box" if soko else str(len(r['objects']))
                plan=json.loads((source/'plans'/(pid+'.json')).read_text())
                assert plan['cost']==r['optimal_cost']==len(plan['actions'])
                if soko:
                    meta=r['sokoban'];board=Board(meta['n'],tuple(meta['floors']),tuple(meta['goals']))
                    initial=(meta['initial'][0],tuple(meta['initial'][1]));path=board.replay(initial,plan['actions'])
                    saved_trajectory=set(path);location={board.name(x):x for x in board.floors}
                    structure=soko_structure(r,board,validation)
                    action_count=len(board.links)+sum(board.links.get((target,direction)) is not None for (_,direction),target in board.links.items())
                    keys=spatial_keys(board.n,board.floors,board.goals,initial[0],initial[1])
                    named_problem=digest([board.n,board.floors,board.goals,initial]);problem_eq=keys['problem_lattice']
                    problem_d4=keys['problem_d4'];geometry=keys['geometry_d4'];geometry_lattice=keys['geometry_lattice']
                else:
                    objects=r['objects'];path=trajectory(frozenset(r['initial_state']),plan['actions'],blocks.actions(objects))
                    assert set(r['goal_predicates'])<=path[-1]
                    saved_trajectory=set(path);structure=bw_structure(objects,r['initial_state'],r['goal_predicates'])
                    action_count=len(blocks.actions(objects));geometry=geometry_lattice=problem_d4=None
                    named_problem=digest([sorted(objects),sorted(r['initial_state']),sorted(r['goal_predicates'])])
                    problem_eq=registry.identify(objects,r['initial_state'],r['goal_predicates'])
                pr=dict(domain=domain,cohort=cohort,size=size,split=split,problem_id=pid,optimal_plan_length=r['optimal_cost'],
                    sampled_states=len(r['sampled_states']),grounded_predicates=len(r['grounded_predicates']),grounded_actions=action_count,
                    problem_named_key=named_problem,problem_equivalent_key=problem_eq,problem_d4_key=problem_d4,
                    geometry_d4_key=geometry,geometry_lattice_key=geometry_lattice,**structure)
                seen=set();trajectory_covered=set()
                for si,s in enumerate(r['sampled_states']):
                    atoms=frozenset(s['predicates']);cost=s['optimal_cost_to_go'];sources=tuple(sorted(s['sources']))
                    assert type(cost)==int and cost>=0 and set(sources)<=set(SOURCES) and sources
                    if soko:
                        robot=[location[a.split()[1]] for a in atoms if a.startswith('at-robot ')]
                        boxes_=tuple(sorted(location[a.split()[1]] for a in atoms if a.startswith('box-at ')))
                        compact=(robot[0],boxes_) if len(robot)==1 else None
                        valid=compact is not None and board.valid(compact) and atoms==board.atoms(compact)
                        goal=valid and board.goal(compact)
                        state_named=digest([board.n,board.floors,compact])
                        state_goal_named=digest([board.n,board.floors,board.goals,compact])
                        sk=spatial_keys(board.n,board.floors,board.goals,compact[0],compact[1]) if valid else {}
                        state_eq=sk.get('state_lattice');state_goal_eq=sk.get('problem_lattice');state_goal_d4=sk.get('problem_d4')
                        state_d4=sk.get('state_d4')
                    else:
                        compact=atoms;valid=blocks.valid(atoms,objects);goal=set(r['goal_predicates'])<=atoms
                        state_named=digest([sorted(objects),sorted(atoms)])
                        state_goal_named=digest([sorted(objects),sorted(atoms),sorted(r['goal_predicates'])])
                        state_eq=digest([len(objects),sorted(map(len,towers(atoms,objects))),sum(a.startswith('holding ') for a in atoms)])
                        state_goal_eq=registry.identify(objects,atoms,r['goal_predicates'])
                        state_goal_d4=state_d4=None
                    if not valid:quality.append(dict(cohort=cohort,problem_id=pid,sample=si,issue='invalid_state'))
                    if (cost==0)!=goal:quality.append(dict(cohort=cohort,problem_id=pid,sample=si,issue='goal_cost_mismatch'))
                    if state_named in seen:quality.append(dict(cohort=cohort,problem_id=pid,sample=si,issue='duplicate_within_problem'))
                    seen.add(state_named)
                    on_path=compact in saved_trajectory
                    if on_path:trajectory_covered.add(compact)
                    samples.append(dict(domain=domain,cohort=cohort,size=size,split=split,problem_id=pid,sample_index=si,
                        cost_to_go=cost,initial_optimal_cost=r['optimal_cost'],normalized_cost_to_go=cost/r['optimal_cost'] if r['optimal_cost'] else None,
                        is_goal=bool(goal),sources='+'.join(sources),source_count=len(sources),label_method=s['label_method'],
                        on_saved_optimal_trajectory=on_path,cost_exceeds_initial=cost>r['optimal_cost'],
                        close_to_goal_including_goal=cost<=3,near_non_goal=0<cost<=3,
                        state_named_key=state_named,state_equivalent_key=state_eq,state_d4_key=state_d4,
                        state_goal_named_key=state_goal_named,state_goal_equivalent_key=state_goal_eq,state_goal_d4_key=state_goal_d4))
                pr.update(saved_optimal_trajectory_states=len(saved_trajectory),sampled_saved_trajectory_states=len(trajectory_covered),
                          saved_trajectory_coverage=len(trajectory_covered)/len(saved_trajectory),
                          sampled_goal_states=sum(s['is_goal'] for s in samples[-len(r['sampled_states']):]))
                problems.append(pr)
            print(f'Loaded {cohort}/{split}: {len(problems)} problems, {len(samples)} total labels',flush=True)
    return problems,samples,quality,dict(exact_renaming_classes=registry.counter,vf2_comparisons=registry.vf2_comparisons,
                                       named_state_goal_cache_entries=len(registry.cache))


def groups(rows):
    result=defaultdict(list)
    for row in rows:
        for size in (row['size'],'all'):
            for split in (row['split'],'all'):
                result[(row['domain'],row['cohort'],size,split)].append(row)
    return result


def group_label(key):return dict(zip(('domain','cohort','size','split'),key))


def aggregate(problems,samples):
    pg,sg=groups(problems),groups(samples)
    composition=[];difficulty=[];structural=[];sources=[];source_costs=[];deadlocks=[]
    numeric_structures=['initial_towers','initial_max_tower_height','initial_mean_tower_height','goal_towers',
        'goal_max_tower_height','goal_mean_tower_height','goal_specified_chain_components','goal_max_specified_chain_length',
        'initially_satisfied_goal_predicates','initially_satisfied_goal_fraction','misplaced_blocks','misplaced_block_fraction',
        'support_constrained_blocks','support_unconstrained_blocks','accessible_floor_cells','obstacles','obstacle_fraction',
        'initial_robot_reachable_without_pushing','initial_robot_box_manhattan_min','initial_robot_box_manhattan_mean',
        'initial_robot_box_floor_distance_min','initial_robot_box_floor_distance_mean','initial_robot_box_approach_distance',
        'initial_robot_valid_push_position_distance','initial_box_target_assignment_manhattan',
        'initial_box_target_assignment_floor_distance','initial_box_target_assignment_floor_distance_per_box',
        'initial_boxes_on_targets','saved_trajectory_coverage','sampled_goal_states']
    keys=set(pg)
    for domain,cohort,size,_ in list(keys):
        for split in SPLITS:keys.add((domain,cohort,size,split))
    for key in sorted(keys):
        pp,ss=pg.get(key,[]),sg.get(key,[]);base=group_label(key)
        predicates=[r['grounded_predicates'] for r in pp];actions=[r['grounded_actions'] for r in pp]
        composition.append(dict(**base,problems=len(pp),unique_problem_ids=len({r['problem_id'] for r in pp}),
            sampled_states=len(ss),exact_labels=len(ss),
            unique_named_problems=len({r.get('problem_named_key',r['problem_id']) for r in pp}),unique_equivalent_problems=len({r.get('problem_equivalent_key',r['problem_id']) for r in pp}),
            unique_named_states=len({r.get('state_named_key',i) for i,r in enumerate(ss)}),unique_named_state_goal_pairs=len({r.get('state_goal_named_key',i) for i,r in enumerate(ss)}),complete_goals=sum(r['complete_goal'] for r in pp),
            partial_goals=sum(r['partial_goal'] for r in pp),box_placement_complete=sum(r.get('box_placement_complete',False) for r in pp),
            predicates_min=min(predicates,default=None),predicates_mean=float(np.mean(predicates)) if predicates else None,
            predicates_max=max(predicates,default=None),predicates_total=sum(predicates),actions_min=min(actions,default=None),
            actions_mean=float(np.mean(actions)) if actions else None,actions_max=max(actions,default=None),actions_total=sum(actions)))
        for metric,values in [('optimal_plan_length',[r['optimal_plan_length'] for r in pp]),
                              ('cost_to_go',[r['cost_to_go'] for r in ss]),
                              ('normalized_cost_to_go',[r['normalized_cost_to_go'] for r in ss])]:
            difficulty.append(dict(**base,metric=metric,**describe(values)))
        if ss:
            goals=sum(r['is_goal'] for r in ss);nong=len(ss)-goals
            difficulty.append(dict(**base,metric='coverage',count=len(ss),
                goal_states=goals,goal_state_fraction=goals/len(ss),
                goal_states_with_zero_cost_fraction=sum(r['is_goal'] and r['cost_to_go']==0 for r in ss)/goals if goals else None,
                zero_cost_fraction=sum(r['cost_to_go']==0 for r in ss)/len(ss),
                close_to_goal_including_goal_fraction=sum(r['cost_to_go']<=3 for r in ss)/len(ss),
                near_non_goal_fraction=sum(0<r['cost_to_go']<=3 for r in ss)/nong if nong else None,
                relative_close_fraction=sum(r['normalized_cost_to_go'] is not None and r['normalized_cost_to_go']<=.25 for r in ss)/len(ss),
                exceeds_initial_cost_fraction=sum(r['cost_exceeds_initial'] for r in ss)/len(ss),
                off_saved_optimal_trajectory_fraction=sum(not r['on_saved_optimal_trajectory'] for r in ss)/len(ss),
                cost_at_least_10_fraction=sum(r['cost_to_go']>=10 for r in ss)/len(ss),
                cost_at_least_20_fraction=sum(r['cost_to_go']>=20 for r in ss)/len(ss)))
        for metric in numeric_structures:
            values=[r.get(metric) for r in pp if r.get(metric) is not None]
            if values:structural.append(dict(**base,metric=metric,**describe(values)))
        for name in SOURCES:
            included=[r for r in ss if name in r['sources'].split('+')]
            fractional=sum(1/r['source_count'] for r in included)
            sources.append(dict(**base,source=name,total_states=len(ss),membership_count=len(included),
                membership_fraction=len(included)/len(ss) if ss else None,
                fractional_credit_count=fractional,fractional_credit_fraction=fractional/len(ss) if ss else None,
                exclusive_count=sum(r['sources']==name for r in ss)))
            if included:
                source_costs.append(dict(**base,source=name,**describe([r['cost_to_go'] for r in included]),
                    mean_normalized_cost_to_go=float(np.mean([r['normalized_cost_to_go'] for r in included])),
                    exceeds_initial_cost_fraction=sum(r['cost_exceeds_initial'] for r in included)/len(included),
                    off_saved_trajectory_fraction=sum(not r['on_saved_optimal_trajectory'] for r in included)/len(included)))
        if pp and base['domain']=='sokoban':
            generation=[r for r in pp if r['generation_graph_complete']]
            audited=[r for r in pp if r['audited_reachable_states'] is not None]
            gr=sum(r['generation_reachable_states'] for r in generation);gd=sum(r['generation_deadlock_states'] for r in generation)
            ar=sum(r['audited_reachable_states'] for r in audited);ad=sum(r['audited_deadlock_states'] for r in audited)
            deadlocks.append(dict(**base,problems=len(pp),generation_complete_problems=len(generation),
                generation_reachable_states=gr,generation_deadlock_states=gd,generation_deadlock_frequency=gd/gr if gr else None,
                generation_static_deadlock_states=sum(r['generation_static_deadlock_states'] or 0 for r in generation),
                generation_dynamic_deadlock_states=sum(r['generation_dynamic_deadlock_states'] or 0 for r in generation),
                audited_problems=len(audited),audited_reachable_states=ar,audited_deadlock_states=ad,
                audited_deadlock_frequency=ad/ar if ar else None,
                audited_macro_deadlock_frequency=float(np.mean([r['audited_deadlock_frequency'] for r in audited])) if audited else None,
                finite_cost_labels=len(ss),deadlocked_states_with_finite_labels=0))
    combos=[]
    for key,ss in sorted(sg.items()):
        for name,count in Counter(r['sources'] for r in ss).items():combos.append(dict(**group_label(key),source_combination=name,states=count,fraction=count/len(ss)))
    return dict(composition=composition,difficulty=difficulty,structural=structural,source_composition=sources,
                source_cost_statistics=source_costs,source_combinations=combos,deadlocks=deadlocks,
                structural_configuration_coverage=structural_configuration_coverage(problems))



def structural_configuration_coverage(problems):
    result=[]
    for key,rr in sorted(groups(problems).items()):
        if key[2]=='all' or key[3]!='all':continue
        base=group_label(key)
        if key[0]=='blocksworld':
            n=rr[0]['blocks'];partition_counts=[0]*(n+1);partition_counts[0]=1
            for part in range(1,n+1):
                for total in range(part,n+1):partition_counts[total]+=partition_counts[total-part]
            complete=[r for r in rr if r['complete_goal']]
            result.append(dict(**base,problems=len(rr),complete_goals=len(complete),
                initial_tower_height_partitions=len({tuple(r['initial_tower_heights']) for r in rr}),
                complete_goal_tower_height_partitions=len({tuple(r['goal_tower_heights']) for r in complete}),
                possible_tower_height_partitions=partition_counts[n],
                initial_towers_mean=float(np.mean([r['initial_towers'] for r in rr])),
                complete_goal_towers_mean=float(np.mean([r['goal_towers'] for r in complete])) if complete else None,
                initial_max_height_mean=float(np.mean([r['initial_max_tower_height'] for r in rr])),
                complete_goal_max_height_mean=float(np.mean([r['goal_max_tower_height'] for r in complete])) if complete else None,
                initially_satisfied_goal_fraction_mean=float(np.mean([r['initially_satisfied_goal_fraction'] for r in rr])),
                misplaced_support_goal_blocks_mean=float(np.mean([r['misplaced_blocks'] for r in rr]))))
        else:
            result.append(dict(**base,problems=len(rr),grid_n=rr[0]['grid_n'],boxes=rr[0]['boxes'],
                unique_floor_layouts_d4=len({r['geometry_d4_key'] for r in rr}),
                unique_floor_layouts_lattice=len({r['geometry_lattice_key'] for r in rr}),
                floor_cells_mean=float(np.mean([r['accessible_floor_cells'] for r in rr])),
                obstacles_mean=float(np.mean([r['obstacles'] for r in rr])),
                robot_box_floor_distance_min_mean=float(np.mean([r['initial_robot_box_floor_distance_min'] for r in rr])),
                box_target_assignment_floor_distance_mean=float(np.mean([r['initial_box_target_assignment_floor_distance'] for r in rr])),
                all_floor_geometries_connected=all(r['floor_geometry_connected'] for r in rr)))
    return result


def leakage(problems,samples):
    within=[];cross=[];conflicts=[];examples=[]
    for entity,rows,modes in [('problem',problems,{'named':'problem_named_key','equivalent':'problem_equivalent_key','d4':'problem_d4_key','geometry_d4':'geometry_d4_key','geometry_lattice':'geometry_lattice_key'}),
                              ('state',samples,{'named':'state_named_key','equivalent':'state_equivalent_key','d4':'state_d4_key'}),
                              ('state_goal',samples,{'named':'state_goal_named_key','equivalent':'state_goal_equivalent_key','d4':'state_goal_d4_key'})]:
        cohorts=defaultdict(list)
        for row in rows:
            cohorts[(row['domain'],row['cohort'],'all')].append(row)
            cohorts[(row['domain'],row['cohort'],row['size'])].append(row)
        for (domain,cohort,size),rr in sorted(cohorts.items()):
            for mode,field in modes.items():
                available=[r for r in rr if r.get(field) is not None]
                if not available:continue
                bysplit={split:[r for r in available if r['split']==split] for split in SPLITS}
                counters={split:Counter(r[field] for r in bysplit[split]) for split in SPLITS}
                base=dict(domain=domain,cohort=cohort,size=size,entity=entity,equivalence=mode)
                for split in SPLITS:
                    c=counters[split];n=len(bysplit[split])
                    within.append(dict(**base,split=split,records=n,unique_classes=len(c),duplicate_excess_records=n-len(c),
                        duplicated_classes=sum(v>1 for v in c.values()),records_in_duplicated_classes=sum(v for v in c.values() if v>1)))
                for left,right in itertools.combinations(SPLITS,2):
                    shared=counters[left].keys()&counters[right].keys()
                    la=sum(counters[left][key] for key in shared);ra=sum(counters[right][key] for key in shared)
                    cross.append(dict(**base,left_split=left,right_split=right,shared_classes=len(shared),
                        left_records_affected=la,right_records_affected=ra,left_records=len(bysplit[left]),right_records=len(bysplit[right]),
                        left_affected_fraction=la/len(bysplit[left]) if bysplit[left] else None,
                        right_affected_fraction=ra/len(bysplit[right]) if bysplit[right] else None))
                if size=='all' and mode in ('named','equivalent'):
                    members=defaultdict(list)
                    for r in available:members[r[field]].append(r)
                    for key,mm in members.items():
                        if entity=='state_goal' and len({r['cost_to_go'] for r in mm})>1:
                            conflicts.append(dict(**base,equivalence_class=key,costs=sorted({r['cost_to_go'] for r in mm}),
                                                  problems=sorted({r['problem_id'] for r in mm})))
                    candidate=[(key,mm) for key,mm in members.items() if len({r['split'] for r in mm})>1]
                    for key,mm in sorted(candidate,key=lambda v:-len(v[1]))[:5]:
                        examples.append(dict(**base,equivalence_class=key,occurrences=len(mm),
                            splits=sorted({r['split'] for r in mm}),examples=[{k:r[k] for k in ('problem_id','split')+(() if entity=='problem' else ('sample_index','cost_to_go'))} for r in mm[:10]]))
    return within,cross,conflicts,examples



def overlap_by_cost(samples):
    rows=[]
    for cohort in COHORTS:
        rr=[r for r in samples if r['cohort']==cohort]
        for mode,field in [('named','state_goal_named_key'),('equivalent','state_goal_equivalent_key')]:
            train={r[field] for r in rr if r['split']=='train'}
            for split in ('validation','test'):
                target=[r for r in rr if r['split']==split]
                for name,condition in [('goal',lambda y:y==0),('non_goal',lambda y:y>0),('1-3',lambda y:1<=y<=3),
                                       ('4-9',lambda y:4<=y<=9),('10-19',lambda y:10<=y<=19),('20+',lambda y:y>=20)]:
                    group=[r for r in target if condition(r['cost_to_go'])]
                    affected=sum(r[field] in train for r in group)
                    rows.append(dict(cohort=cohort,equivalence=mode,affected_split=split,matching_split='train',cost_stratum=name,
                        states=len(group),affected_states=affected,affected_fraction=affected/len(group) if group else None))
    return rows


def large_bias(root):
    source=root/'blocksworld-scalability';manifest=json.loads((source/'manifest.json').read_text());ids=[t['problem_id'] for t in manifest['tasks']]
    random.Random(manifest['config']['seed']).shuffle(ids)
    splits={pid:'train' if i<int(.8*len(ids)) else 'validation' if i<int(.9*len(ids)) else 'test' for i,pid in enumerate(ids)}
    rows=[]
    for t in manifest['tasks']:
        pid=t['problem_id'];attempt=json.loads((source/'attempts'/(pid+'.json')).read_text())
        lama_path=root/'blocksworld-lama-first'/'plans'/(pid+'.json');lama=json.loads(lama_path.read_text()) if lama_path.exists() else None
        rows.append(dict(problem_id=pid,size=len(t['objects']),split=splits[pid],status=attempt['status'],
            solved=attempt['status']=='solved',runtime_seconds=attempt['wall_time_s'],
            optimal_cost=attempt.get('verified_plan_length'),lama_cost_upper_bound=lama['cost'] if lama else None,
            **bw_structure(t['objects'],t['initial'],t['goal'])))
    summaries=[];effects=[]
    metrics=['initial_towers','goal_towers','initial_max_tower_height','goal_max_tower_height','misplaced_blocks',
             'initially_satisfied_goal_fraction','lama_cost_upper_bound']
    for n in sorted({r['size'] for r in rows}):
        group=[r for r in rows if r['size']==n];solved=[r for r in group if r['solved']];failed=[r for r in group if not r['solved']]
        for status in ('solved','timeout','memory_failure'):
            rr=[r for r in group if r['status']==status]
            summaries.append(dict(size=n,status=status,problems=len(rr),generated=len(group),fraction=len(rr)/len(group),
                **{metric+'_mean':float(np.mean([r[metric] for r in rr])) if rr else None for metric in metrics}))
        if solved and failed:
            for metric in metrics:
                x=np.asarray([r[metric] for r in solved],dtype=float);y=np.asarray([r[metric] for r in failed],dtype=float)
                cliff=float(np.mean(np.sign(x[:,None]-y[None,:])))
                effects.append(dict(size=n,metric=metric,solved_n=len(x),timed_out_n=len(y),
                    solved_mean=float(x.mean()),timed_out_mean=float(y.mean()),solved_median=float(np.median(x)),
                    timed_out_median=float(np.median(y)),cliffs_delta_solved_minus_timeout=cliff))
    cells=[]
    for n in sorted({r['size'] for r in rows}):
        for axis in ('initial_towers','goal_towers'):
            for value in sorted({r[axis] for r in rows if r['size']==n}):
                group=[r for r in rows if r['size']==n and r[axis]==value]
                cells.append(dict(size=n,structure=axis,value=value,generated=len(group),solved=sum(r['solved'] for r in group),
                    success_rate=sum(r['solved'] for r in group)/len(group)))
    return rows,summaries,effects,cells



def leakage_components(problems,samples):
    parent={r['problem_id']:r['problem_id'] for r in problems}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    owners={}
    for row in samples:
        key=(row['cohort'],row['state_goal_equivalent_key']);pid=row['problem_id']
        if key in owners:parent[find(pid)]=find(owners[key])
        else:owners[key]=pid
    grouped=defaultdict(list)
    for r in problems:grouped[(r['cohort'],find(r['problem_id']))].append(r)
    rows=[]
    for (cohort,key),rr in grouped.items():
        rows.append(dict(cohort=cohort,component_id=key,size=rr[0]['size'],problems=len(rr),
            sampled_states=sum(r['sampled_states'] for r in rr),splits='+'.join(sorted({r['split'] for r in rr})),
            cross_split=len({r['split'] for r in rr})>1,problem_ids=[r['problem_id'] for r in rr]))
    return sorted(rows,key=lambda r:(r['cohort'],-r['problems'],r['component_id']))


def suggested_cost_weights(samples):
    grouped=defaultdict(Counter)
    def label(cost):return '0' if cost==0 else '1-3' if cost<=3 else '4-9' if cost<=9 else '10-19' if cost<=19 else '20+'
    for r in samples:
        if r['split']=='train':grouped[(r['cohort'],r['size'])][label(r['cost_to_go'])]+=1
    rows=[]
    for (cohort,size),counts in sorted(grouped.items()):
        total=sum(counts.values());raw={k:min(4,max(.25,(total/(len(counts)*v))**.5)) for k,v in counts.items()}
        mean=sum(raw[k]*v for k,v in counts.items())/total
        for cost_bin,count in sorted(counts.items()):
            rows.append(dict(cohort=cohort,size=size,cost_bin=cost_bin,training_states=count,training_fraction=count/total,
                proposed_tempered_cost_weight=raw[cost_bin]/mean,applied=False,
                note='Illustrative train-only cost-stratum weight; resolve leakage and collect missing configurations first'))
    return rows


def inventory(root,problems):
    canonical_ids={r['problem_id'] for r in problems};rows=[]
    for train in sorted(root.glob('*/train.jsonl')):
        folder=train.parent;counts=Counter();ids=[];domains=set()
        for split in SPLITS:
            path=folder/(split+'.jsonl')
            if not path.exists():continue
            for line in path.open():
                r=json.loads(line);counts['problems']+=1;counts['states']+=len(r['sampled_states']);counts[split]+=1
                ids.append(r['problem_id']);domains.add('sokoban' if 'sokoban' in r else 'blocksworld')
        canonical=folder.name in COHORTS.values()
        rows.append(dict(directory=folder.name,domains='+'.join(sorted(domains)),role='canonical' if canonical else 'pilot_or_preliminary_excluded',
            problems=counts['problems'],sampled_states=counts['states'],train=counts['train'],validation=counts['validation'],test=counts['test'],
            problem_ids_also_in_canonical=sum(pid in canonical_ids for pid in ids)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('dataset-distribution-analysis'))
    parser.add_argument('--render-only',action='store_true',help='Rebuild figures/report from saved CSV/JSON after checking source hashes')
    args=parser.parse_args();root=args.root.resolve();out=args.out.resolve()
    if out==root or any((root/p)==out or (root/p) in out.parents for p in COHORTS.values()):parser.error('Output must be separate from datasets')
    if args.render_only:
        manifest=json.loads((out/'input_manifest.json').read_text());root=Path(manifest['root'])
        changed=[p for p,h in manifest['protected_hashes'].items() if file_hash(root/p)!=h]
        if changed:raise ValueError(f'Protected inputs changed: {changed}')
        from .dataset_distribution_report import make_report,load_csv_rows
        data=json.loads((out/'statistics.json').read_text());started=time.perf_counter()
        problems=load_csv_rows(out/'problems.csv');samples=load_csv_rows(out/'states.csv')
        pg,sg=groups(problems),groups(samples)
        for row in data['tables']['composition']:
            key=(row['domain'],row['cohort'],row['size'],row['split']);pp=pg.get(key,[]);ss=sg.get(key,[])
            row.update(unique_named_problems=len({r['problem_named_key'] for r in pp}),
                unique_equivalent_problems=len({r['problem_equivalent_key'] for r in pp}),
                unique_named_states=len({r['state_named_key'] for r in ss}),
                unique_named_state_goal_pairs=len({r['state_goal_named_key'] for r in ss}))
        write_csv(out/'composition.csv',data['tables']['composition'])
        data['tables']['structural_configuration_coverage']=structural_configuration_coverage(problems)
        data['tables']['overlap_by_cost']=overlap_by_cost(samples)
        write_csv(out/'overlap_by_cost.csv',data['tables']['overlap_by_cost'])
        write_csv(out/'structural_configuration_coverage.csv',data['tables']['structural_configuration_coverage'])
        write_json(out/'statistics.json',data)
        summary=make_report(out,problems,samples,data['tables'],data['quality_issues'],data['label_conflicts'],data['isomorphism'])
        changed=[p for p,h in manifest['protected_hashes'].items() if file_hash(root/p)!=h]
        write_json(out/'preservation_report.json',dict(valid=not changed,protected_files=len(manifest['protected_hashes']),changed_files=changed))
        if changed:raise ValueError(f'Protected inputs changed: {changed}')
        summary.update(report_render_seconds=time.perf_counter()-started,protected_files=len(manifest['protected_hashes']),inputs_unchanged=True)
        write_json(out/'analysis_summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
        return
    if (out/'analysis_summary.json').exists():parser.error('Completed report already exists; choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    started=time.perf_counter()
    input_paths=[]
    for directory in list(COHORTS.values())+['blocksworld-lama-first']:
        input_paths.extend(p for p in (root/directory).rglob('*') if p.is_file())
    input_paths.extend((root/'planning_dataset').glob('*.py'))
    input_paths.append(root/'sokoban-oracle-results'/'results.jsonl')
    for path in root.glob('*/train.jsonl'):
        for split in SPLITS:
            p=path.parent/(split+'.jsonl')
            if p.exists():input_paths.append(p)
    protected={str(p.relative_to(root)):file_hash(p) for p in sorted(set(input_paths))}
    write_json(out/'input_manifest.json',dict(analysis_date='2026-11-30',root=str(root),canonical_cohorts=COHORTS,
        protected_hashes=protected,python_environment='workspace .venv-oracle',numpy_version=np.__version__,networkx_version=nx.__version__,
        definitions=dict(close_to_goal='h* <= 3, goals included; near_non_goal reports 1..3 separately',
            normalized_cost='h*(sample)/h*(initial); not a suboptimality gap',
            standard_deviation='population ddof=0; quartiles use linear interpolation',
            sources='multi-label memberships overlap; fractional credit divides one unit equally over memberships',
            goal_completeness='explicit complete Blocksworld arrangement; Sokoban robot unspecified, box placements complete',
            sokoban_equivalence='D4 rotations/reflections, plus optional lattice translation and irrelevant wall-padding removal',
            bw_equivalence='exact colored directed graph isomorphism, WL candidate blocking only')))
    problems,samples,quality,iso=ingest(root)
    assert len(problems)==2035 and len(samples)==90013
    write_csv(out/'problems.csv',problems);write_csv(out/'states.csv',samples)
    print('Computing grouped statistics and exact leakage classes',flush=True)
    tables=aggregate(problems,samples)
    within,cross,conflicts,examples=leakage(problems,samples)
    tables.update(duplicates_within=within,cross_split_overlap=cross,leakage_components=leakage_components(problems,samples),
                  suggested_cost_weights=suggested_cost_weights(samples),overlap_by_cost=overlap_by_cost(samples))
    attempts,bias,effects,cells=large_bias(root)
    tables.update(large_attempts=attempts,timeout_bias_summary=bias,timeout_bias_effects=effects,timeout_structure_coverage=cells,
                  inventory=inventory(root,problems))
    for name,rows in tables.items():write_csv(out/(name+'.csv'),rows)
    write_csv(out/'quality_issues.csv',quality,['cohort','problem_id','sample','issue'])
    write_json(out/'label_conflicts.json',conflicts);write_json(out/'leakage_examples.json',examples)
    write_json(out/'statistics.json',dict(tables=tables,isomorphism=iso,quality_issues=quality,label_conflicts=conflicts))
    from .dataset_distribution_report import make_report
    summary=make_report(out,problems,samples,tables,quality,conflicts,iso)
    changed=[p for p,h in protected.items() if file_hash(root/p)!=h]
    preservation=dict(valid=not changed,protected_files=len(protected),changed_files=changed)
    write_json(out/'preservation_report.json',preservation)
    if changed:raise ValueError(f'Inputs changed: {changed}')
    summary.update(elapsed_seconds=time.perf_counter()-started,protected_files=len(protected),inputs_unchanged=True)
    write_json(out/'analysis_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
