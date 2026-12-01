"""Versioned, leakage-isolated Blocksworld repair data; originals remain read-only.

Small tasks use complete graphs only for 3..6 blocks. Large tasks use bounded
optimal FD searches and constructive upper-bound plans, never enumeration.
"""
import argparse
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from functools import lru_cache
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import signal
import threading
import time
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import lil_matrix
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.pipeline import atomic_json
from planning_dataset.scalability import process_tree
from run_fd_benchmarks import Task,run_task
from .dataset_distribution import BlockRenamingRegistry,bw_structure,digest,file_hash,write_csv,describe

VERSION='1.0.0'
SPLITS=('train','validation','test')
FRACTIONS=np.array([.8,.1,.1])


def bin_cost(y):return '0' if y==0 else '1-3' if y<=3 else '4-9' if y<=9 else '10-19' if y<=19 else '20+'


def difficulty(y):return 'easy_1_3' if y<=3 else 'medium_4_7' if y<=7 else 'hard_8_plus'


@lru_cache(maxsize=4)
def graph(objects):
    if not 3<=len(objects)<=6:raise ValueError('Full graph construction restricted to 3–6 blocks')
    actions=blocks.actions(objects);initial=frozenset({'handempty'}|{f'{p} {x}' for x in objects for p in ('clear','ontable')})
    states=[initial];index={initial:0};forward=[[]];reverse=[[]];queue=deque([0])
    while queue:
        i=queue.popleft();state=states[i]
        for ai,action in enumerate(actions):
            if action.pre<=state:
                target=action.apply(state)
                if target not in index:
                    index[target]=len(states);states.append(target);forward.append([]);reverse.append([]);queue.append(index[target])
                j=index[target];forward[i].append((j,ai));reverse[j].append(i)
    predicates=sorted(set().union(*(a.pre|a.add|a.delete for a in actions)))
    features=np.array([[p in s for p in predicates] for s in states],dtype=bool)
    return dict(states=states,index=index,forward=forward,reverse=reverse,actions=actions,predicates=predicates,features=features)


def bfs(neighbors,starts):
    distance=np.full(len(neighbors),-1,dtype=np.int32);queue=deque(starts)
    distance[list(starts)]=0
    while queue:
        i=queue.popleft()
        for j in neighbors[i]:
            if distance[j]<0:distance[j]=distance[i]+1;queue.append(j)
    if (distance<0).any():raise ValueError('Unexpected unreachable Blocksworld state')
    return distance


@lru_cache(maxsize=512)
def goal_data(objects,goal):
    g=graph(objects);columns=[g['predicates'].index(p) for p in goal]
    indices=np.flatnonzero(g['features'][:,columns].all(axis=1))
    if not len(indices):raise ValueError('Unsatisfiable goal')
    distance=bfs(g['reverse'],list(map(int,indices)))
    closure=tuple(p for p,entailed in zip(g['predicates'],g['features'][indices].all(axis=0)) if entailed)
    return distance,closure


@lru_cache(maxsize=1024)
def initial_distances(objects,initial):
    g=graph(objects);return bfs([[j for j,_ in row] for row in g['forward']],[g['index'][frozenset(initial)]])


def profile(record):
    objects=tuple(record['objects']);g=graph(objects);distance,closure=goal_data(objects,tuple(record['goal_predicates']))
    start=initial_distances(objects,tuple(record['initial_state']));h0=record['optimal_cost']
    if distance[g['index'][frozenset(record['initial_state'])]]!=h0:raise ValueError('Initial optimal label mismatch')
    excess=start+distance-h0
    if (excess<0).any():raise ValueError('Triangle inequality failure')
    high_cut=float(np.quantile(excess[excess>0],.90)) if (excess>0).any() else float('inf')
    high_h=float(np.quantile(distance,.75))
    masks=dict(off_any=excess>0,regressed=distance>h0,high_detour=(excess>0)&(excess>=high_cut),
               high_remaining=(excess>0)&(distance>=high_h))
    targets={k:min(t,int(masks[k].sum())) for k,t in [('off_any',16),('regressed',6),('high_detour',6),('high_remaining',8)]}
    return g,distance,start,excess,closure,masks,targets


def sample_metrics(record,sample,g,distance,start,excess,path_set):
    state=frozenset(sample['predicates']);i=g['index'][state]
    if sample['optimal_cost_to_go']!=int(distance[i]):raise ValueError('Inexact original sampled label')
    return dict(on_saved_optimal_trajectory=state in path_set,on_any_optimal_trajectory=bool(excess[i]==0),
        provably_off_every_optimal_trajectory=bool(excess[i]>0),shortest_initial_to_state=int(start[i]),
        minimum_detour_excess=int(excess[i]),cost_exceeds_initial=bool(distance[i]>record['optimal_cost']))


def quota_counts(samples,g,masks):
    indices=[g['index'][frozenset(s['predicates'])] for s in samples]
    return {k:int(mask[indices].sum()) for k,mask in masks.items()}


def candidate_stream(record,plan,seed,rounds=360):
    rng=random.Random(seed);actions=blocks.actions(record['objects']);initial=frozenset(record['initial_state'])
    saved=trajectory(initial,plan,actions)
    for trial in range(rounds):
        source='perturbed_optimal' if trial%2==0 else 'random'
        if source=='perturbed_optimal':
            index=rng.randrange(len(saved));state=saved[index];prefix=list(plan[:index]);length=rng.randint(2,10)
        else:state=initial;prefix=[];length=rng.randint(8,36)
        for _ in range(length):
            action=rng.choice([a for a in actions if a.pre<=state]);state=action.apply(state);prefix.append(action.name)
        yield state,source,prefix



def tower_biased_candidates(record,seed,rounds=180):
    """Random legal intermediate arrangements reached by applicable construction.

    Uniformly choosing a tower count exposes rare tall misarrangements more
    often than a stationary uniform-action walk. The dataset goal never changes.
    """
    rng=random.Random(seed);objects=record['objects'];actions={a.name:a for a in blocks.actions(objects)}
    for trial in range(rounds):
        state=frozenset(record['initial_state']);prefix=[]
        def apply(name):
            nonlocal state
            state=actions[name].apply(state);prefix.append(name)
        held=[a.split()[1] for a in state if a.startswith('holding ')]
        if held:apply('put-down '+held[0])
        while any(a.startswith('on ') for a in state):
            choices=[a for a in actions.values() if a.name.startswith('unstack ') and a.pre<=state]
            action=rng.choice(choices);x=action.name.split()[1];apply(action.name);apply('put-down '+x)
        order=rng.sample(objects,len(objects));tower_count=rng.randint(1,len(objects))
        cuts=sorted(rng.sample(range(1,len(objects)),tower_count-1))
        for left,right in zip([0]+cuts,cuts+[len(objects)]):
            stack=order[left:right]
            for below,above in zip(stack,stack[1:]):apply('pick-up '+above);apply(f'stack {above} {below}')
        if trial%2:
            # Include holding/intermediate configurations, not just handempty arrangements.
            for _ in range(rng.randint(1,4)):
                a=rng.choice([a for a in actions.values() if a.pre<=state]);apply(a.name)
        yield state,'random',prefix


def augment_small(record,plan,seed,existing=None,owners=None,split=None,registry=None,limit=12,candidate_mode='walk'):
    g,dist,start,excess,closure,masks,targets=profile(record)
    original=existing is None
    result=dict(record);samples=[dict(s) for s in (record['sampled_states'] if original else existing)]
    path_set=set(trajectory(frozenset(record['initial_state']),plan,g['actions']))
    for sample in samples:
        sample.setdefault('original_sample',original)
        sample['repair_metadata']=sample_metrics(record,sample,g,dist,start,excess,path_set)
    seen={frozenset(s['predicates']) for s in samples};counts=quota_counts(samples,g,masks);added=[]
    stream=tower_biased_candidates(record,seed) if candidate_mode=='tower_biased' else candidate_stream(record,plan,seed)
    for state,source,prefix in stream:
        if len(added)>=limit or all(counts[k]>=targets[k] for k in targets):break
        if state in seen:continue
        i=g['index'][state]
        if excess[i]<=0 or dist[i]==0:continue
        improvement=sum(counts[k]<targets[k] and mask[i] for k,mask in masks.items())
        if not improvement:continue
        identity=registry.identify(record['objects'],state,closure) if registry is not None else None
        if owners is not None and identity in owners and owners[identity]!=split:continue
        if owners is not None:owners[identity]=split
        sample=dict(predicates=sorted(state),optimal_cost_to_go=int(dist[i]),sources=[source],label_method='reverse-bfs',
            original_sample=False,augmentation_source='random_tower_construction' if candidate_mode=='tower_biased' else 'applicable_action_walk',
            repair_metadata=sample_metrics(record,dict(predicates=state,optimal_cost_to_go=int(dist[i])),g,dist,start,excess,path_set),
            trace_from_initial=prefix,trace_length=len(prefix),observed_history_excess=len(prefix)+int(dist[i])-record['optimal_cost'])
        if identity is not None:sample['isolation_class']=identity
        if trajectory(frozenset(record['initial_state']),prefix,g['actions'])[-1]!=state:raise ValueError('Bad generated witness')
        samples.append(sample);added.append(sample);seen.add(state)
        for k,mask in masks.items():counts[k]+=int(mask[i])
    result.update(sampled_states=samples,goal_closure_for_isolation=list(closure),dataset_version=VERSION,
        complete_goal_as_stored=blocks.valid(frozenset(record['goal_predicates']),record['objects']),
        effective_complete_goal=blocks.valid(frozenset(closure),record['objects']),training_eligible=True)
    return result,dict(original_states=len(record['sampled_states']),added_states=len(added),targets=targets,counts=counts,
                       unmet_targets={k:targets[k]-counts[k] for k in targets if counts[k]<targets[k]})


def assign_problem_groups(records,registry,seed=42,semantic_balance=False):
    groups=defaultdict(list)
    for record in records:
        key=registry.identify(record['objects'],record['initial_state'],record['goal_closure_for_isolation'])
        record['problem_isolation_class']=key;groups[key].append(record)
    keys=sorted(groups);m=len(keys);strata=defaultdict(lambda:np.zeros(m))
    for j,key in enumerate(keys):
        for r in groups[key]:
            n=len(r['objects']);goal='complete' if r['complete_goal_as_stored'] else 'partial';tier=difficulty(r['optimal_cost'])
            for tag in [('size',n),('goal',n,goal),('difficulty',n,tier),('joint',n,goal,tier)]:strata[tag][j]+=1
            if semantic_balance:
                effective='complete' if r['effective_complete_goal'] else 'partial'
                strata[('effective_goal',n,effective)][j]+=1;strata[('effective_joint',n,effective,tier)][j]+=1
    soft=[(tag,v) for tag,v in sorted(strata.items(),key=lambda v:str(v[0])) if tag[0]!='size']
    k=len(soft)*3;variables=m*3+k
    objective=np.zeros(variables)
    for i,(tag,v) in enumerate(soft):objective[m*3+i*3:m*3+(i+1)*3]=(4 if tag[0] in ('goal','effective_goal') else 2 if tag[0]=='difficulty' else 1)/max(v.sum(),1)
    rng=random.Random(seed)
    objective[:m*3]=np.array([rng.random()*1e-8 for _ in range(m*3)])
    extra=6 if semantic_balance else 0
    rows=m+12+extra+2*k;matrix=lil_matrix((rows,variables));low=np.full(rows,-np.inf);high=np.full(rows,np.inf);row=0
    for j in range(m):matrix[row,j*3:j*3+3]=1;low[row]=high[row]=1;row+=1
    for n in (3,4,5,6):
        vector=strata[('size',n)]
        for s,fraction in enumerate(FRACTIONS):
            matrix[row,np.arange(m)*3+s]=vector;low[row]=high[row]=int(vector.sum()*fraction);row+=1
    if semantic_balance:
        for field in ('complete_goal_as_stored','effective_complete_goal'):
            vector=np.array([sum(r[field] for r in groups[key]) for key in keys],dtype=float);total=int(vector.sum())
            targets=[round(total*.8),round(total*.1)];targets.append(total-sum(targets))
            for split,target in enumerate(targets):
                matrix[row,np.arange(m)*3+split]=vector;low[row]=high[row]=target;row+=1
    for i,(tag,v) in enumerate(soft):
        for s,fraction in enumerate(FRACTIONS):
            slack=m*3+i*3+s;target=float(v.sum()*fraction)
            matrix[row,np.arange(m)*3+s]=v;matrix[row,slack]=-1;high[row]=target;row+=1
            matrix[row,np.arange(m)*3+s]=-v;matrix[row,slack]=-1;high[row]=-target;row+=1
    started=time.perf_counter()
    solved=milp(objective,integrality=np.r_[np.ones(m*3),np.zeros(k)],bounds=Bounds(np.zeros(variables),np.r_[np.ones(m*3),np.full(k,np.inf)]),
        constraints=LinearConstraint(matrix.tocsr(),low,high),options=dict(time_limit=45,mip_rel_gap=.01))
    relaxed=False
    if solved.x is None:
        relaxed=True
        for i in range(m,m+12):low[i]=max(1,low[i]-3);high[i]+=3
        for i in range(m+12,m+12+extra):low[i]=max(0,low[i]-2);high[i]+=2
        solved=milp(objective,integrality=np.r_[np.ones(m*3),np.zeros(k)],bounds=Bounds(np.zeros(variables),np.r_[np.ones(m*3),np.full(k,np.inf)]),
            constraints=LinearConstraint(matrix.tocsr(),low,high),options=dict(time_limit=45,mip_rel_gap=.02))
    if solved.x is None:raise RuntimeError(f'No feasible grouped split: {solved.message}')
    assignment={}
    for j,key in enumerate(keys):
        values=solved.x[j*3:j*3+3]
        if abs(values.sum()-1)>1e-6 or max(values)<1-1e-6:raise ValueError('Nonintegral split')
        for r in groups[key]:assignment[r['problem_id']]=SPLITS[int(np.argmax(values))]
    return assignment,dict(problem_equivalence_groups=m,solver_status=int(solved.status),solver_message=solved.message,
        objective=float(solved.fun),mip_gap=float(solved.mip_gap),seconds=time.perf_counter()-started,size_tolerance=3 if relaxed else 0,
        fractions=dict(zip(SPLITS,map(float,FRACTIONS))),effective_goal_balanced=semantic_balance,goal_tolerance=2 if relaxed and semantic_balance else 0,grouping='initial-state + exact positive-goal logical closure, modulo object renaming')


def isolate_states(records,assignment,registry,seed=42):
    members=defaultdict(list);anchors={};owners={}
    for r in records:
        split=assignment[r['problem_id']];initial=frozenset(r['initial_state'])
        for sample in r['sampled_states']:
            key=registry.identify(r['objects'],sample['predicates'],r['goal_closure_for_isolation'])
            sample['isolation_class']=key;members[key].append((r,sample,split))
            if frozenset(sample['predicates'])==initial:
                if key in anchors and anchors[key]!=split:raise ValueError('Initial anchors conflict')
                anchors[key]=split
    expected=Counter();current=Counter();remaining=[]
    def cell(r,s,split):return len(r['objects']),split,bin_cost(s['optimal_cost_to_go'])
    for key,mm in members.items():
        splits={v[2] for v in mm}
        for r,s,sp in mm:expected[cell(r,s,sp)]+=1
        if key in anchors:owners[key]=anchors[key]
        elif len(splits)==1:owners[key]=next(iter(splits))
        else:remaining.append((key,mm))
        if key in owners:
            for r,s,sp in mm:
                if sp==owners[key]:current[cell(r,s,sp)]+=1
    rng=random.Random(seed);rng.shuffle(remaining);remaining.sort(key=lambda v:-len(v[1]))
    for key,mm in remaining:
        values={}
        for split in {v[2] for v in mm}:
            local=Counter(cell(r,s,sp) for r,s,sp in mm if sp==split)
            values[split]=sum(count/max(expected[c],1)*max(.05,1-current[c]/max(expected[c],1)) for c,count in local.items())
        selected=max(sorted(values),key=lambda sp:values[sp]);owners[key]=selected
        for r,s,sp in mm:
            if sp==selected:current[cell(r,s,sp)]+=1
    output=[];quarantine=[]
    for r in records:
        split=assignment[r['problem_id']];kept=[]
        for sample in r['sampled_states']:
            owner=owners[sample['isolation_class']]
            if owner==split:kept.append(sample)
            else:quarantine.append(dict(problem_id=r['problem_id'],problem_split=split,class_owner_split=owner,
                reason='equivalent_state_goal_owned_by_other_split',sample=sample))
        if not any(s['predicates']==r['initial_state'] for s in kept):raise ValueError('Initial state was removed')
        output.append(dict(r,sampled_states=kept,split=split))
    return output,quarantine,owners


def prepare_small(root,out,seed):
    path=out/'small';path.mkdir(exist_ok=True);audit=out/'audit_only';audit.mkdir(exist_ok=True)
    for folder in ('unpruned_records','small_generation','small_reference_plans'):(audit/folder).mkdir(exist_ok=True)
    records=[json.loads(line) for split in SPLITS for line in (root/'dataset-1000'/(split+'.jsonl')).open()]
    records.sort(key=lambda r:(len(r['objects']),r['problem_id']))
    if len(records)!=1000:raise ValueError('Expected existing 1,000 small problems')
    augmented=[];plans={};original_splits={}
    for split in SPLITS:
        for line in (root/'dataset-1000'/(split+'.jsonl')).open():original_splits[json.loads(line)['problem_id']]=split
    for i,record in enumerate(records):
        pid=record['problem_id'];plan=json.loads((root/'dataset-1000'/'plans'/(pid+'.json')).read_text());plans[pid]=plan['actions']
        checkpoint=audit/'unpruned_records'/(pid+'.json')
        if checkpoint.exists():new=json.loads(checkpoint.read_text())
        else:
            new,stats=augment_small(record,plan['actions'],seed+int(digest(pid)[:12],16))
            new['original_split']=original_splits[pid];atomic_json(checkpoint,new);atomic_json(audit/'small_generation'/(pid+'.json'),stats)
            atomic_json(audit/'small_reference_plans'/(pid+'.json'),plan)
        augmented.append(new)
        if (i+1)%100==0:print(f'Small exact analysis/augmentation {i+1}/1000',flush=True)
    registry=BlockRenamingRegistry()
    assignment,solver=assign_problem_groups(augmented,registry,seed)
    isolated,quarantine,owners=isolate_states(augmented,assignment,registry,seed)
    released=[];fills=[]
    for i,r in enumerate(isolated):
        revised,stats=augment_small(r,plans[r['problem_id']],seed+100000+int(digest(r['problem_id'])[:12],16),
            existing=r['sampled_states'],owners=owners,split=r['split'],registry=registry,limit=12)
        revised['split']=r['split'];released.append(revised);fills.append(dict(problem_id=r['problem_id'],**stats))
    (path/'records').mkdir(exist_ok=True)
    for r in released:atomic_json(path/'records'/(r['problem_id']+'.json'),r)
    for split in SPLITS:
        with (path/(split+'.jsonl')).open('w') as stream:
            for r in released:
                if r['split']==split:stream.write(json.dumps(r,sort_keys=True)+'\n')
    with (audit/'isolation_removed_states.jsonl').open('w') as stream:
        for q in quarantine:stream.write(json.dumps(q,sort_keys=True)+'\n')
    atomic_json(path/'split_manifest.json',dict(version=VERSION,assignment=assignment,solver=solver,
        state_class_ownership=owners,ownership_rule='Initial anchors fixed; singleton classes retained; shared classes assigned by macro-split/cost-stratum retention gain',
        training_inputs_only=['small/train.jsonl'],audit_only_not_training=['audit_only/*','large_evaluation/*']))
    atomic_json(audit/'post_isolation_fill.json',fills)
    return records,released,augmented,quarantine



def refill_structural_coverage(out,seed):
    small=out/'small';audit=out/'audit_only';marker=audit/'structural_refill.json'
    if marker.exists():
        print('Owned structural refill already committed',flush=True);return
    records=[json.loads(p.read_text()) for p in (small/'records').glob('*.json')]
    records.sort(key=lambda r:(len(r['objects']),r['problem_id']))
    registry=BlockRenamingRegistry();owners={};by_pid={r['problem_id']:r for r in records}
    for r in records:
        for s in r['sampled_states']:
            key=registry.identify(r['objects'],s['predicates'],r['goal_closure_for_isolation']);s['isolation_class']=key
            if key in owners and owners[key]!=r['split']:raise ValueError('Pre-refill leakage')
            owners[key]=r['split']
        r['problem_isolation_class']=registry.identify(r['objects'],r['initial_state'],r['goal_closure_for_isolation'])
    previous={r['problem_id']:r for r in json.loads((audit/'post_isolation_fill.json').read_text())}
    diagnostics=[];updated=[]
    for i,r in enumerate(records):
        pid=r['problem_id'];plan=json.loads((audit/'small_reference_plans'/(pid+'.json')).read_text())['actions']
        new,stats=augment_small(r,plan,seed+200000+int(digest(pid)[:12],16),existing=r['sampled_states'],owners=owners,
            split=r['split'],registry=registry,limit=12,candidate_mode='tower_biased')
        new['split']=r['split'];updated.append(new);diagnostics.append(dict(problem_id=pid,**stats))
        previous[pid]['structural_refill_added']=stats['added_states'];previous[pid]['counts']=stats['counts'];previous[pid]['unmet_targets']=stats['unmet_targets']
    # Refresh ordinal class references in audit-only quarantine; class ownership itself is unchanged.
    quarantined=[]
    for line in (audit/'isolation_removed_states.jsonl').open():
        q=json.loads(line);r=by_pid[q['problem_id']];key=registry.identify(r['objects'],q['sample']['predicates'],r['goal_closure_for_isolation'])
        if owners[key]!=q['class_owner_split']:raise ValueError('Quarantine ownership changed')
        q['sample']['isolation_class']=key;quarantined.append(q)
    for r in updated:atomic_json(small/'records'/(r['problem_id']+'.json'),r)
    for split in SPLITS:
        with (small/(split+'.jsonl')).open('w') as stream:
            for r in updated:
                if r['split']==split:stream.write(json.dumps(r,sort_keys=True)+'\n')
    with (audit/'isolation_removed_states.jsonl').open('w') as stream:
        for q in quarantined:stream.write(json.dumps(q,sort_keys=True)+'\n')
    sm=json.loads((small/'split_manifest.json').read_text());sm['state_class_ownership']=owners
    sm['structural_refill']='Tower-biased random applicable construction; no existing owner can change'
    atomic_json(small/'split_manifest.json',sm);atomic_json(audit/'post_isolation_fill.json',list(previous.values()))
    atomic_json(marker,dict(complete=True,new_exact_states=sum(r['added_states'] for r in diagnostics),problems=diagnostics))
    print(f"Owned structural refill added {sum(r['added_states'] for r in diagnostics)} exact off-optimal states",flush=True)



def balance_semantic_goals(out,seed):
    small=out/'small';audit=out/'audit_only';marker=audit/'semantic_goal_balance.json'
    if marker.exists():return
    unpruned=[json.loads(p.read_text()) for p in (audit/'unpruned_records').glob('*.json')]
    current={p.stem:json.loads(p.read_text()) for p in (small/'records').glob('*.json')}
    pool=[]
    for base in unpruned:
        pid=base['problem_id'];samples={tuple(v['predicates']):dict(v) for v in base['sampled_states']}
        for v in current[pid]['sampled_states']:samples.setdefault(tuple(v['predicates']),dict(v))
        base['sampled_states']=list(samples.values());base.pop('split',None);pool.append(base)
    pool.sort(key=lambda r:(len(r['objects']),r['problem_id']))
    registry=BlockRenamingRegistry();assignment,solver=assign_problem_groups(pool,registry,seed,semantic_balance=True)
    isolated,quarantine,owners=isolate_states(pool,assignment,registry,seed)
    released=[];fills=[]
    for r in isolated:
        pid=r['problem_id'];plan=json.loads((audit/'small_reference_plans'/(pid+'.json')).read_text())['actions']
        new,stats=augment_small(r,plan,seed+300000+int(digest(pid)[:12],16),existing=r['sampled_states'],owners=owners,
            split=r['split'],registry=registry,limit=12)
        new['split']=r['split'];released.append(new);fills.append(dict(problem_id=pid,**stats))
    for r in pool:atomic_json(audit/'unpruned_records'/(r['problem_id']+'.json'),r)
    for r in released:atomic_json(small/'records'/(r['problem_id']+'.json'),r)
    for split in SPLITS:
        with (small/(split+'.jsonl')).open('w') as stream:
            for r in released:
                if r['split']==split:stream.write(json.dumps(r,sort_keys=True)+'\n')
    with (audit/'isolation_removed_states.jsonl').open('w') as stream:
        for q in quarantine:stream.write(json.dumps(q,sort_keys=True)+'\n')
    atomic_json(audit/'post_isolation_fill.json',fills)
    sm=json.loads((small/'split_manifest.json').read_text());sm.update(assignment=assignment,solver=solver,state_class_ownership=owners)
    atomic_json(small/'split_manifest.json',sm)
    old=audit/'structural_refill.json'
    if old.exists():old.rename(audit/'structural_refill_before_goal_balance.json')
    atomic_json(marker,dict(complete=True,solver=solver,all_candidate_pool_states=sum(len(r['sampled_states']) for r in pool)))
    print('Explicit and semantically complete goal distributions rebalanced',flush=True)



def training_export(record):
    # Search-derived distances, traces and equivalence IDs are audit metadata,
    # not features. Keep the released train/validation/test schema minimal.
    fields=('problem_id','domain_pddl','problem_pddl','objects','grounded_predicates','initial_state','goal_predicates','optimal_cost')
    result={k:record[k] for k in fields}
    result.update(dataset_version=VERSION,split=record['split'],training_eligible=record['split']=='train',
        sampled_states=[{k:s[k] for k in ('predicates','optimal_cost_to_go','sources','label_method')} for s in record['sampled_states']])
    return result


def export_small_training(out):
    small=out/'small';records=[json.loads(p.read_text()) for p in (small/'records').glob('*.json')]
    records.sort(key=lambda r:(len(r['objects']),r['problem_id']))
    for r in records:
        r['training_eligible']=r['split']=='train'
        atomic_json(small/'records'/(r['problem_id']+'.json'),r)
    for split in SPLITS:
        with (small/(split+'.jsonl')).open('w') as stream:
            for r in records:
                if r['split']==split:stream.write(json.dumps(training_export(r),sort_keys=True)+'\n')


def inverse_plan(plan):
    inverse={'pick-up':'put-down','put-down':'pick-up','stack':'unstack','unstack':'stack'}
    return [' '.join([inverse[parts[0]]]+parts[1:]) for parts in (p.split() for p in reversed(plan))]


def large_candidates(task,lama,optimal,seed):
    rng=random.Random(seed);actions=blocks.actions(task['objects']);initial=frozenset(task['initial'])
    lama_states=trajectory(initial,lama,actions);known_states=set(trajectory(initial,optimal,actions)) if optimal is not None else set()
    all_reference=set(lama_states)|known_states;seen={initial};results=[]
    # Saved LAMA plans provide a constructive completion even when the initial optimum is unknown.
    for mode in ('lama_mid','random_initial_walk','perturbed_lama_late'):
        accepted=None
        for trial in range(200):
            if mode=='lama_mid':index=max(1,len(lama)//2+rng.randint(-3,3));index=min(index,len(lama)-1);length=0 if trial==0 else rng.randint(2,6)
            elif mode=='random_initial_walk':index=0;length=rng.randint(16,28)
            else:index=max(0,len(lama)-rng.randint(6,12));length=rng.randint(3,7)
            state=lama_states[index];walk=[]
            for _ in range(length):
                action=rng.choice([a for a in actions if a.pre<=state]);state=action.apply(state);walk.append(action.name)
            if state in seen or set(task['goal'])<=state or state in known_states:continue
            if mode!='lama_mid' and state in all_reference:continue
            completion=inverse_plan(walk)+lama[index:]
            if not set(task['goal'])<=trajectory(state,completion,actions)[-1]:raise ValueError('Upper-bound witness invalid')
            witness=lama[:index]+walk
            if trajectory(initial,witness,actions)[-1]!=state:raise ValueError('State-generation witness invalid')
            sid=task['problem_id']+'-repair-'+digest(sorted(state))[:16]
            accepted=dict(state_id=sid,problem_id=task['problem_id'],objects=task['objects'],initial=task['initial'],goal=task['goal'],
                state=sorted(state),source=mode,reference_lama_index=index,perturbation_actions=walk,trace_from_initial=witness,trace_length=len(witness),
                upper_bound_plan=completion,constructive_upper_bound=len(completion),initial_optimal_cost=len(optimal) if optimal is not None else None,
                on_known_optimal_trajectory=False if optimal is not None else None,
                optimal_trajectory_membership='off_saved_optimal_path' if optimal is not None else 'unknown_initial_optimum',
                training_eligible=False)
            seen.add(state);break
        if accepted is None:raise ValueError('Cannot find diverse large repair candidate')
        results.append(accepted)
    return results


def label_large(candidate,config,output):
    out=Path(output);sid=candidate['state_id'];peak=[0];wall=[False];stop=threading.Event();deadline=time.monotonic()+config['state_timeout']
    def monitor():
        while not stop.is_set():
            rss,children=process_tree(os.getpid());peak[0]=max(peak[0],rss)
            if time.monotonic()>=deadline:
                wall[0]=bool(children) or wall[0]
                for pid in reversed(children):
                    try:os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            stop.wait(.05)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        result=run_task(Task('blocks',sid,out/'domain.pddl',out/'tasks'/(sid+'.pddl')),Path(config['fd']),out/'runs'/sid,
                        'astar(lmcut())',None,config['state_timeout'],config['memory_mib'],False)
    finally:stop.set();thread.join()
    timeout=result.timeout or wall[0] or result.returncode in (21,23,24)
    logs=Path(result.stdout_file).read_text()+Path(result.stderr_file).read_text()
    memory=result.returncode in (20,22,24) or bool(re.search(r'out of memory|bad_alloc|cannot allocate memory',logs,re.I))
    row=dict(state_id=sid,problem_id=candidate['problem_id'],blocks=len(candidate['objects']),source=candidate['source'],
        status='timeout' if timeout else 'memory_failure' if memory else 'planner_failure',
        exact_cost_to_go=None,solution_upper_bound=candidate['constructive_upper_bound'],constructive_upper_bound=candidate['constructive_upper_bound'],
        timeout=timeout,memory_failure=memory,peak_planner_rss_mib=peak[0]/1024,result=asdict(result))
    if result.returncode==0 and result.solved and not timeout and result.sas_plan_file:
        content=Path(result.sas_plan_file).read_text();plan=[line.strip()[1:-1] for line in content.splitlines() if line.strip().startswith('(')]
        certificate=re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)',content)
        state=frozenset(candidate['state']);end=trajectory(state,plan,blocks.actions(candidate['objects']))[-1]
        if (not certificate or int(certificate[1])!=len(plan) or result.plan_cost!=len(plan) or result.plan_length!=len(plan)
            or not set(candidate['goal'])<=end or len(plan)>candidate['constructive_upper_bound']):
            row.update(status='verification_failure')
        else:
            row.update(status='exact',exact_cost_to_go=len(plan),solution_upper_bound=len(plan),
                observed_history_excess=candidate['trace_length']+len(plan)-candidate['initial_optimal_cost'] if candidate['initial_optimal_cost'] is not None else None)
            atomic_json(out/'plans'/(sid+'.json'),dict(state_id=sid,actions=plan,cost=len(plan),proof='Fast Downward astar(lmcut()), successful exit, replayed unit-cost certificate'))
    atomic_json(out/'attempts'/(sid+'.json'),row)
    return row


def export_large(root,out,candidates):
    source=root/'blocksworld-scalability';tasks=json.loads((source/'manifest.json').read_text())['tasks'];by_problem=defaultdict(list)
    attempts={}
    for c in candidates:
        by_problem[c['problem_id']].append(c);p=out/'attempts'/(c['state_id']+'.json')
        if p.exists():attempts[c['state_id']]=json.loads(p.read_text())
    rows=[];unresolved=[]
    for task in tasks:
        pid=task['problem_id'];original=source/'records'/(pid+'.json');initial_attempt=json.loads((source/'attempts'/(pid+'.json')).read_text())
        lama=json.loads((root/'blocksworld-lama-first'/'plans'/(pid+'.json')).read_text())
        if original.exists():r=json.loads(original.read_text());r['sampled_states']=[dict(s,original_sample=True) for s in r['sampled_states']]
        else:r=dict(problem_id=pid,domain_pddl=blocks.DOMAIN,problem_pddl=blocks.problem(pid,task['objects'],task['initial'],task['goal']),
            objects=task['objects'],initial_state=task['initial'],goal_predicates=task['goal'],optimal_cost=None,
            grounded_predicates=sorted(set().union(*(a.pre|a.add|a.delete for a in blocks.actions(task['objects'])))),sampled_states=[])
        r.update(dataset_version=VERSION,split='evaluation_only',training_eligible=False,initial_solver_status=initial_attempt['status'],
                 initial_plan_upper_bound=lama['cost'],repair_state_attempts=[])
        for c in by_problem[pid]:
            attempt=attempts.get(c['state_id']);r['repair_state_attempts'].append(dict(state_id=c['state_id'],status=attempt['status'] if attempt else 'pending',
                solution_upper_bound=attempt['solution_upper_bound'] if attempt else c['constructive_upper_bound']))
            if attempt and attempt['status']=='exact':
                r['sampled_states'].append(dict(predicates=c['state'],optimal_cost_to_go=attempt['exact_cost_to_go'],
                    sources=['lama'] if c['source']=='lama_mid' else ['random'] if c['source']=='random_initial_walk' else ['perturbed_lama'],
                    label_method='fd',original_sample=False,source_state_id=c['state_id'],
                    on_saved_optimal_trajectory=c['on_known_optimal_trajectory'],observed_history_excess=attempt.get('observed_history_excess')))
            elif attempt:
                unresolved.append(dict(problem_id=pid,state_id=c['state_id'],predicates=c['state'],status=attempt['status'],
                    solution_cost_upper_bound=attempt['solution_upper_bound'],optimal_cost_to_go=None,source=c['source']))
        atomic_json(out/'records'/(pid+'.json'),r);rows.append(r)
    with (out/'evaluation.jsonl').open('w') as stream:
        for r in rows:stream.write(json.dumps(r,sort_keys=True)+'\n')
    with (out/'unresolved_states.jsonl').open('w') as stream:
        for r in unresolved:stream.write(json.dumps(r,sort_keys=True)+'\n')
    atomic_json(out/'checkpoint.json',dict(problems=50,candidate_states=len(candidates),attempted=len(attempts),exact=sum(r['status']=='exact' for r in attempts.values()),
        timeouts=sum(r['timeout'] for r in attempts.values()),memory_failures=sum(r['memory_failure'] for r in attempts.values()),complete=len(attempts)==len(candidates)))
    return rows,list(attempts.values())


def prepare_large(root,out,config):
    for name in ('candidates','attempts','plans','tasks','runs','records','upper_bound_plans'):(out/name).mkdir(exist_ok=True,parents=True)
    (out/'domain.pddl').write_text(blocks.DOMAIN)
    tasks=json.loads((root/'blocksworld-scalability'/'manifest.json').read_text())['tasks'];candidates=[]
    for task in tasks:
        pid=task['problem_id'];lama=json.loads((root/'blocksworld-lama-first'/'plans'/(pid+'.json')).read_text())['actions']
        p=root/'blocksworld-scalability'/'plans'/(pid+'.json');optimal=json.loads(p.read_text())['actions'] if p.exists() else None
        for c in large_candidates(task,lama,optimal,config['seed']+int(digest(pid)[:12],16)):
            candidates.append(c);atomic_json(out/'candidates'/(c['state_id']+'.json'),c)
            atomic_json(out/'upper_bound_plans'/(c['state_id']+'.json'),dict(state_id=c['state_id'],actions=c['upper_bound_plan'],
                cost=c['constructive_upper_bound'],cost_status='verified_upper_bound_not_exact_label'))
            (out/'tasks'/(c['state_id']+'.pddl')).write_text(blocks.problem(c['state_id'],c['objects'],c['state'],c['goal']))
    return candidates


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'));parser.add_argument('--out',type=Path,default=Path('blocksworld-repair-v1'))
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--state-timeout',type=int,default=30);parser.add_argument('--memory-mib',type=int,default=8192)
    args=parser.parse_args();root=args.root.resolve();out=args.out.resolve()
    protected_folders=['dataset-1000','blocksworld-scalability','blocksworld-lama-first','sokoban-1000']
    if min(args.workers,args.state_timeout,args.memory_mib)<=0:parser.error('Positive limits required')
    if out==root or any(out==root/d or root/d in out.parents for d in protected_folders):parser.error('Separate output directory required')
    out.mkdir(exist_ok=True,parents=True);lock=(out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=[p for d in protected_folders for p in (root/d).rglob('*') if p.is_file()]
    paths+=list((root/'planning_dataset').glob('*.py'))
    protected={str(p.relative_to(root)):file_hash(p) for p in paths}
    fd=json.loads((root/'blocksworld-scalability'/'manifest.json').read_text())['config']['fd']
    config=dict(version=VERSION,root=str(root),seed=args.seed,state_timeout=args.state_timeout,memory_mib=args.memory_mib,fd=fd,
        small_labeling='exact distances on complete 3–6-block graphs only',large_labeling='bounded FD astar(lmcut()) per state',
        split_target=dict(zip(SPLITS,map(float,FRACTIONS))),large_candidates_per_problem=3)
    mp=out/'manifest.json'
    if mp.exists():
        manifest=json.loads(mp.read_text())
        if manifest['config']!=config or manifest['protected_source_hashes']!=protected:parser.error('Resume configuration or protected inputs changed')
    else:atomic_json(mp,dict(config=config,protected_source_hashes=protected,training_inputs=['small/train.jsonl'],
        held_out_inputs=['small/validation.jsonl','small/test.jsonl','large_evaluation/evaluation.jsonl'],
        never_training=['small/records/*','audit_only/*','large_evaluation/unresolved_states.jsonl','large_evaluation/upper_bound_plans/*']))
    current_manifest=json.loads(mp.read_text())
    current_manifest['never_training']=['small/records/*','audit_only/*','large_evaluation/*']
    atomic_json(mp,current_manifest)
    if not (out/'small'/'split_manifest.json').exists():
        original,small,unpruned,quarantine=prepare_small(root,out,args.seed)
    else:print('Small corrected dataset already committed; skipping generation and split optimization',flush=True)
    refill_structural_coverage(out,args.seed)
    balance_semantic_goals(out,args.seed)
    refill_structural_coverage(out,args.seed)
    export_small_training(out)
    large=out/'large_evaluation';large.mkdir(exist_ok=True)
    candidates=prepare_large(root,large,config)
    available=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])//1024
    if available<args.memory_mib+2048:parser.error('Insufficient available memory for one planner plus reserve')
    workers=min(args.workers,os.cpu_count() or 1,max(1,(available-4096)//args.memory_mib))
    atomic_json(out/'resources.json',dict(workers=workers,available_memory_mib=available,cpu_count=os.cpu_count()))
    pending=[c for c in candidates if not (large/'attempts'/(c['state_id']+'.json')).exists()]
    print(f'Large evaluation: {len(candidates)} candidates, {len(pending)} pending; workers={workers}, per-state timeout={args.state_timeout}s',flush=True)
    export_large(root,large,candidates)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(label_large,c,config,str(large)):c for c in pending}
        for future in as_completed(futures):
            row=future.result();print(json.dumps({k:row[k] for k in ('state_id','blocks','status','exact_cost_to_go','solution_upper_bound')}),flush=True)
            export_large(root,large,candidates)
    from .blocksworld_repair_report import report
    summary=report(root,out)
    changed=[p for p,h in protected.items() if file_hash(root/p)!=h]
    atomic_json(out/'preservation_report.json',dict(valid=not changed,protected_files=len(protected),changed_files=changed))
    if changed:raise ValueError('Protected source files changed')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
