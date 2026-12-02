"""Independent v2 release builder: exact FD labels, no large-state enumeration.

Run: .venv-oracle/bin/python -m experiments.blocksworld_repair_v2
Eight Python threads coordinate eight isolated, RAM-limited native FD searches.
This module never loads KEV or changes v1/training/oracle source files.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import fcntl
from functools import lru_cache
import hashlib
import html
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import warnings
from types import SimpleNamespace
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import lil_matrix
import torch
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.pipeline import atomic_json
from planning_dataset.scalability import arrangement
from run_fd_benchmarks import parse_fd_output
from experiments.blocksworld_repair_dataset import candidate_stream,tower_biased_candidates,inverse_plan
from experiments.dataset_distribution import BlockRenamingRegistry,bw_structure,digest,file_hash,write_csv
from experiments.oracle_overfit import BoundedLPView,evaluate_weights
from planning_dataset.action_oracle import solve_action_lp
from planning_dataset.constraints import blocksworld_layer

VERSION='2.0.0'
SPLITS=('train','validation','test')
EVENT_LOCK=threading.Lock()
ACTIVE_LOCK=threading.Lock()
ACTIVE={}


def append(path,row):
    with EVENT_LOCK:
        with path.open('a') as f:
            f.write(json.dumps(row,sort_keys=True)+'\n')
            f.flush()


def predicates(objects):
    return sorted(set().union(*(a.pre|a.add|a.delete for a in blocks.actions(objects))))


@lru_cache(maxsize=4)
def legality(objects):
    """Compact exact legal-state MILP, not an enumeration of states.

    Binary fluents, one support/block, at most one held block, clear/child/held
    identity, and continuous topological ranks excluding support cycles.
    """
    objects=tuple(objects);ps=predicates(objects);p=len(ps);n=len(objects);index={a:i for i,a in enumerate(ps)}
    rows=[];lower=[];upper=[]
    def add(terms,lo,hi):
        row={index[k] if isinstance(k,str) else k:v for k,v in terms.items()}
        rows.append(row);lower.append(lo);upper.append(hi)
    for x in objects:
        add({f'ontable {x}':1,f'holding {x}':1,**{f'on {x} {y}':1 for y in objects if x!=y}},1,1)
        add({f'clear {x}':1,f'holding {x}':1,**{f'on {y} {x}':1 for y in objects if x!=y}},1,1)
    add({'handempty':1,**{f'holding {x}':1 for x in objects}},1,1)
    for i,x in enumerate(objects):
        for j,y in enumerate(objects):
            if i!=j:
                add({p+i:-1,p+j:1,f'on {x} {y}':n},-np.inf,n-1)
    matrix=lil_matrix((len(rows),p+n))
    for i,row in enumerate(rows):
        for j,value in row.items():matrix[i,j]=value
    return ps,LinearConstraint(matrix.tocsc(),lower,upper)


def goal_closure(objects,goal,witness):
    """All entailed positive atoms, via counterexample MILPs, without search graph.

    Initially only atoms true in a known legal goal completion can be entailed.
    Minimize their count; each counterexample removes non-entailed atoms.
    Termination at count=len(candidates) proves every remaining atom entailed.
    """
    objects=tuple(objects);goal=set(goal);witness=frozenset(witness)
    if not blocks.valid(witness,objects) or not goal<=witness:raise ValueError('Bad goal witness')
    if blocks.valid(frozenset(goal),objects):return sorted(goal)
    ps,constraint=legality(objects);p=len(ps);n=len(objects);index={a:i for i,a in enumerate(ps)}
    low=np.zeros(p+n);high=np.r_[np.ones(p),np.full(n,n-1)]
    for atom in goal:low[index[atom]]=1
    candidates=set(witness)
    while True:
        objective=np.zeros(p+n)
        for atom in candidates:objective[index[atom]]=1
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
            result=milp(objective,integrality=np.r_[np.ones(p),np.zeros(n)],bounds=Bounds(low,high),
                constraints=constraint,options={'threads':1,'time_limit':30,'mip_rel_gap':0.})
        if result.status!=0 or result.x is None:raise RuntimeError(f'Goal closure not certified: {result.message}')
        completion=frozenset(a for a,v in zip(ps,result.x[:p]) if v>.5)
        if not blocks.valid(completion,objects) or not goal<=completion:raise ValueError('Legality model mismatch')
        retained=candidates&completion
        if retained==candidates:return sorted(candidates)
        candidates=retained


def partitions(n,minimum=1):
    if n==0:
        yield ()
    for x in range(minimum,n+1):
        for rest in partitions(n-x,x):yield (x,)+rest


def partition_state(objects,lengths,held=False):
    state=set();offset=0
    for length in lengths:
        tower=objects[offset:offset+length];offset+=length
        state.update([f'ontable {tower[0]}',f'clear {tower[-1]}'])
        state.update(f'on {x} {y}' for y,x in zip(tower,tower[1:]))
    if held:state.add(f'holding {objects[-1]}')
    else:state.add('handempty')
    assert blocks.valid(frozenset(state),objects)
    return sorted(state)


class TaskFactory:
    """Stronger-than-required split isolation: no shared semantic goal class.

    Goal-only isolation under renaming implies isolation of every sampled
    state/goal pair. Complete goal types are reserved before generating tasks.
    Existing v1 8/10 evaluation goal types are excluded from the extension.
    """
    def __init__(self,source,seed,existing):
        self.seed=seed;self.registry=BlockRenamingRegistry();self.pairs=BlockRenamingRegistry();self.owners={};self.complete={}
        external=Path(source)/'large_evaluation/evaluation.jsonl'
        if external.exists():
            for line in external.open():
                r=json.loads(line)
                if len(r['objects']) in (8,10):
                    goal=r['goal_predicates']
                    if not blocks.valid(frozenset(goal),r['objects']):raise ValueError('External goal needs semantic closure')
                    self.owners[self.registry.identify(r['objects'],[],goal)]='external_evaluation'
        for n in (8,10):
            objects=[f'b{i}' for i in range(n)];types=[]
            for held in (False,True):
                for lengths in partitions(n-int(held)):
                    goal=partition_state(objects,lengths,held)
                    key=self.registry.identify(objects,[],goal)
                    if key not in self.owners:types.append((key,goal))
            random.Random(seed+n).shuffle(types)
            # Reserve full goal types for all splits before the pilot consumes any.
            for i,(key,goal) in enumerate(types):
                split=SPLITS[i%3] if i<9 else ('train' if i%10<8 else 'validation' if i%10==8 else 'test')
                self.owners[key]=split;self.complete.setdefault((n,split),[]).append(goal)
            if any(not self.complete.get((n,s)) for s in SPLITS):raise ValueError('Insufficient complete goal types')
        for task in existing:
            key=self.registry.identify(task['objects'],[],task['goal_closure'])
            if key in self.owners and self.owners[key]!=task['split']:raise ValueError('Resume goal ownership changed')
            self.owners[key]=task['split']
            self.pairs.identify(task['objects'],task['initial_state'],task['goal_closure'])
        self.seen_pairs=set(self.pairs.cache.values())

    def make(self,n,index):
        split='train' if index%10<8 else 'validation' if index%10==8 else 'test'
        complete=(index//10+index%10)%2==0
        objects=[f'b{i}' for i in range(n)]
        for attempt in range(10000):
            rng=random.Random(self.seed+n*1000003+index*10007+attempt)
            initial,_=arrangement(objects,[1,2,3,max(2,n//2),n][(index+attempt)%5],rng)
            if rng.random()<.2:
                action=rng.choice([a for a in blocks.actions(objects) if a.pre<=set(initial)])
                initial=sorted(action.apply(frozenset(initial)))
            if complete:
                goal=rng.choice(self.complete[(n,split)])
                renamed=dict(zip(objects,rng.sample(objects,len(objects))))
                goal=sorted(' '.join([a.split()[0]]+[renamed[x] for x in a.split()[1:]]) for a in goal)
                target=goal
            else:
                target,_=arrangement(objects,rng.randint(1,n),rng)
                candidates=sorted(set(target)-{'handempty'})
                fraction=(.15,.35,.6,.8)[(index//10+attempt)%4]
                goal=sorted(rng.sample(candidates,max(1,min(len(candidates)-1,round(len(candidates)*fraction)))))
            if set(goal)<=set(initial):continue
            closure=goal_closure(objects,goal,target)
            key=self.registry.identify(objects,[],closure)
            if key in self.owners and self.owners[key]!=split:continue
            pair=self.pairs.identify(objects,initial,closure)
            if pair in self.seen_pairs:continue
            self.owners[key]=split;self.seen_pairs.add(pair)
            pid='bw-v2-'+digest([objects,initial,goal])[:20]
            return dict(problem_id=pid,objects=objects,initial_state=initial,goal_predicates=goal,
                goal_closure=closure,split=split,size_index=index,seed=rng.getrandbits(63),
                complete_goal=blocks.valid(frozenset(goal),objects),structure=bw_structure(objects,initial,goal))
        raise RuntimeError(f'Unable to generate diverse isolated task {n}/{index}')


def initialize_cache(out):
    connection=sqlite3.connect(out/'cache.sqlite',timeout=120)
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('CREATE TABLE IF NOT EXISTS exact (key TEXT PRIMARY KEY,cost INTEGER,plan TEXT,proof TEXT,origin INTEGER)')
    connection.commit();connection.close()


def exact_plan(task,state,goal,config,out,connection,purpose):
    key=digest([blocks.DOMAIN,task['objects'],sorted(state),sorted(goal)])
    cached=connection.execute('SELECT cost,plan,proof,origin FROM exact WHERE key=?',(key,)).fetchone()
    if cached:
        return dict(cost=cached[0],plan=json.loads(cached[1]),proof=cached[2],origin=bool(cached[3]),cache_hit=True)
    call_id=key[:20]+'-'+uuid.uuid4().hex[:10]
    work=out/'solver_runs'/call_id;work.mkdir(parents=True)
    (work/'domain.pddl').write_text(blocks.DOMAIN)
    (work/'problem.pddl').write_text(blocks.problem(call_id,task['objects'],state,goal))
    plan_path=work/'sas_plan'
    command=[sys.executable,config['fd'],'--plan-file',str(plan_path),
        '--overall-memory-limit',str(config['memory_mib'])+'M','--overall-time-limit',str(config['timeout'])+'s',
        str(work/'domain.pddl'),str(work/'problem.pddl'),'--search','astar(lmcut())']
    started=time.perf_counter();timed_out=False
    with (work/'stdout.txt').open('w') as stdout,(work/'stderr.txt').open('w') as stderr:
        proc=subprocess.Popen(command,cwd=work,stdout=stdout,stderr=stderr,start_new_session=True,
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        with ACTIVE_LOCK:ACTIVE[proc.pid]=call_id
        try:
            try:code=proc.wait(timeout=config['timeout'])
            except subprocess.TimeoutExpired:
                timed_out=True
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                code=proc.wait()
        finally:
            with ACTIVE_LOCK:ACTIVE.pop(proc.pid,None)
    seconds=time.perf_counter()-started
    text=(work/'stdout.txt').read_text(errors='replace')+'\n'+(work/'stderr.txt').read_text(errors='replace')
    parsed=parse_fd_output(text,plan_path)
    timed_out=timed_out or code in (21,23,24)
    event=dict(call_id=call_id,problem_id=task['problem_id'],blocks=len(task['objects']),purpose=purpose,
        state=sorted(state),goal=sorted(goal),seconds=seconds,command=command,returncode=code,
        timeout=timed_out,status='timeout' if timed_out else 'unverified',exact_cost=None,
        nonoptimal_upper_bound=parsed['plan_cost'],work_dir=str(work),peak_memory_kb=parsed['peak_memory_kb'])
    solved=None
    if code==0 and not timed_out and parsed['solved'] and plan_path.exists():
        content=plan_path.read_text()
        plan=[line.strip()[1:-1] for line in content.splitlines() if line.strip().startswith('(')]
        certificate=re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)',content)
        states=trajectory(frozenset(state),plan,blocks.actions(task['objects']))
        if not certificate or int(certificate[1])!=len(plan) or parsed['plan_cost']!=len(plan) or parsed['plan_length']!=len(plan):
            raise ValueError('Unverified optimal plan cost')
        if not set(goal)<=states[-1] or not all(blocks.valid(s,task['objects']) for s in states):
            raise ValueError('Invalid exact-plan replay')
        rows=[]
        for i,s in enumerate(states):
            cache_key=digest([blocks.DOMAIN,task['objects'],sorted(s),sorted(goal)])
            old=connection.execute('SELECT cost FROM exact WHERE key=?',(cache_key,)).fetchone()
            if old and old[0]!=len(plan)-i:raise ValueError('Exact suffix cache conflict')
            rows.append((cache_key,len(plan)-i,json.dumps(plan[i:]),call_id,int(i==0)))
        connection.executemany('INSERT OR IGNORE INTO exact VALUES (?,?,?,?,?)',rows);connection.commit()
        event.update(status='exact',exact_cost=len(plan),suffix_states=len(states)-1)
        solved=dict(cost=len(plan),plan=plan,proof=call_id,origin=True,cache_hit=False)
    atomic_json(work/'result.json',event)
    append(out/'solver_calls.jsonl',event)
    if not solved:append(out/'unresolved_states.jsonl',event)
    return solved


def lower_bound(initial,state):
    # Any action adds/deletes at most three atoms; this is a sound path lower bound.
    return max(math.ceil(len(state-initial)/3),math.ceil(len(initial-state)/3))


def build_problem(task,config,output):
    out=Path(output);pid=task['problem_id'];destination=out/'records'/(pid+'.json')
    if destination.exists():return json.loads(destination.read_text())
    connection=sqlite3.connect(out/'cache.sqlite',timeout=120)
    initial=frozenset(task['initial_state']);goal=frozenset(task['goal_predicates']);actions=blocks.actions(task['objects'])
    progress=out/'progress'/(pid+'.json')
    saved=json.loads(progress.read_text()) if progress.exists() else dict(pool={},processed_roots=0)
    pool=saved['pool'];processed=saved['processed_roots']
    try:
        optimal=exact_plan(task,initial,goal,config,out,connection,'initial')
        if optimal is None:raise RuntimeError(f'Initial state not solved: {pid}; resume can retry')
        h0=optimal['cost'];plan=optimal['plan'];optimal_states=trajectory(initial,plan,actions)
        path_set=set(optimal_states)
        record=dict(task,optimal_cost=h0)
        def add(state,cost,source,proof,origin,trace,lb,certificate=None):
            if not blocks.valid(state,task['objects']):raise ValueError('Illegal sampled state')
            identity=digest(sorted(state));off=lb+cost>h0
            if identity in pool:
                old=pool[identity]
                if old['optimal_cost_to_go']!=cost:raise ValueError('Conflicting exact labels')
                old['sources']=sorted(set(old['sources'])|{source})
                if lb>old['repair_metadata']['initial_distance_lower_bound']:
                    old['repair_metadata'].update(lower_bound_certificate=certificate,initial_distance_lower_bound=lb,
                        provably_off_every_optimal_trajectory=off,minimum_detour_excess_lower_bound=max(0,lb+cost-h0))
                return
            pool[identity]=dict(predicates=sorted(state),optimal_cost_to_go=cost,sources=[source],
                label_method='fast-downward-astar-lmcut' if origin else 'optimal-plan-suffix',proof_call=proof,
                trace_from_initial=trace,repair_metadata=dict(lower_bound_certificate=certificate,initial_distance_lower_bound=lb,
                    provably_off_every_optimal_trajectory=off,minimum_detour_excess_lower_bound=max(0,lb+cost-h0),
                    on_saved_optimal_trajectory=state in path_set),label_origin='independent_solver' if origin else 'optimal_suffix')
        # Reserve representative initial optimal trajectory states, including initial and goal.
        for i in sorted(set(np.linspace(0,len(plan),min(12,len(plan)+1),dtype=int).tolist())):
            add(optimal_states[i],len(plan)-i,'optimal',optimal['proof'],i==0,plan[:i],i,dict(method='initial_optimal_prefix',index=i))
        def enough():
            values=list(pool.values())
            return len(values)>=config['samples'] and sum(v['repair_metadata']['provably_off_every_optimal_trajectory'] for v in values)>=config['off_min'] and all(sum(source in v['sources'] for v in values)>=8 for source in ('random','perturbed_optimal'))
        walks=iter(candidate_stream(record,plan,task['seed'],rounds=1000))
        towers=iter(tower_biased_candidates(record,task['seed']+1,rounds=1000))
        for iteration in range(200):
            if enough():break
            state,source,trace=next(towers if iteration%3==0 else walks)
            if iteration<processed:continue
            root=frozenset(state)
            result=exact_plan(task,root,goal,config,out,connection,source)
            processed=iteration+1
            if result is None:
                atomic_json(progress,dict(pool=pool,processed_roots=processed));continue
            branch=trajectory(root,result['plan'],actions)
            root_lb=lower_bound(initial,root)
            distance=None
            # Exact initial->root distance certifies off-every-optimal-path states,
            # even when their remaining cost alone does not exceed h*(initial).
            if sum(v['repair_metadata']['provably_off_every_optimal_trajectory'] for v in pool.values())<config['off_min']:
                distance=exact_plan(task,initial,root,config,out,connection,'repair_distance_certificate')
                if distance is not None:root_lb=distance['cost']
            for j,s in enumerate(branch):
                lb=max(lower_bound(initial,s),root_lb-j)
                # Unit-cost inverse_plan makes root_lb-j a sound lower bound.
                if j and trajectory(s,inverse_plan(result['plan'][:j]),actions)[-1]!=root:
                    raise ValueError('Inverse path certificate failed')
                add(s,len(result['plan'])-j,source,result['proof'],j==0 and result['origin'] and not result['cache_hit'],trace+result['plan'][:j],lb,
                    dict(method='distance_minus_prefix',proof=distance['proof'],distance=distance['cost'],root=sorted(root),prefix=result['plan'][:j]) if distance is not None else dict(method='atom_difference'))
            atomic_json(progress,dict(pool=pool,processed_roots=processed))
        if not enough():raise RuntimeError(f'Insufficient exact repair coverage: {pid}, pool={len(pool)}')
        # Greedy quota selection; all labels and proof metadata stay in the audit record.
        values=list(pool.values());selected=[];seen=set()
        def choose(predicate,count):
            for sample in values:
                key=tuple(sample['predicates'])
                if len(selected)>=config['samples'] or count<=0:break
                if key not in seen and predicate(sample):selected.append(sample);seen.add(key);count-=1
        choose(lambda s:s['predicates']==sorted(initial),1)
        choose(lambda s:s['optimal_cost_to_go']==0,1)
        choose(lambda s:'optimal' in s['sources'],min(8,len(optimal_states)))
        choose(lambda s:s['repair_metadata']['provably_off_every_optimal_trajectory'],config['off_min'])
        for source in ('perturbed_optimal','random'):choose(lambda s:source in s['sources'],8)
        choose(lambda s:True,config['samples'])
        if len(selected)!=config['samples']:raise ValueError('Wrong sampled-state count')
        # If overlap in earlier quotas consumed capacity, verify rather than invent coverage.
        if sum(s['repair_metadata']['provably_off_every_optimal_trajectory'] for s in selected)<config['off_min']:
            raise ValueError('Selected repair quota not achieved')
        result=dict(task,dataset_version=VERSION,domain_pddl=blocks.DOMAIN,
            problem_pddl=blocks.problem(pid,task['objects'],initial,goal),grounded_predicates=predicates(task['objects']),
            optimal_cost=h0,sampled_states=selected,training_eligible=task['split']=='train',initial_plan=plan,
            initial_proof=optimal['proof'],candidate_pool_states=len(pool),processed_roots=processed)
        atomic_json(destination,result)
        return result
    finally:connection.close()


def public_record(r):
    keys=('problem_id','domain_pddl','problem_pddl','objects','grounded_predicates','initial_state','goal_predicates','optimal_cost',
        'dataset_version','split','training_eligible')
    result={k:r[k] for k in keys}
    result['sampled_states']=[{k:s[k] for k in ('predicates','optimal_cost_to_go','sources','label_method')} for s in r['sampled_states']]
    return result


def validate_records(records,out,expected_per_size=None):
    registry=BlockRenamingRegistry();owners={};ids=set();states=0;off=0
    for r in records:
        pid=r['problem_id'];n=len(r['objects'])
        if n not in (8,10) or pid in ids:raise ValueError('Unexpected size/duplicate ID')
        ids.add(pid)
        if r['grounded_predicates']!=predicates(r['objects']):raise ValueError('Predicate order mismatch')
        initial=frozenset(r['initial_state']);goal=set(r['goal_predicates']);actions=blocks.actions(r['objects'])
        path=trajectory(initial,r['initial_plan'],actions)
        if len(path)-1!=r['optimal_cost'] or not goal<=path[-1]:raise ValueError('Bad initial certificate')
        if len(r['sampled_states'])!=50 or len({tuple(s['predicates']) for s in r['sampled_states']})!=50:
            raise ValueError('Require fifty unique exact states')
        if not any(s['predicates']==r['initial_state'] for s in r['sampled_states']):raise ValueError('Missing initial')
        # Stronger goal-only isolation proves exact/renamed/logical state-goal isolation.
        key=registry.identify(r['objects'],[],r['goal_closure'])
        if key in owners and owners[key]!=r['split']:raise ValueError('Cross-split semantic goal overlap')
        owners[key]=r['split']
        count=0
        for s in r['sampled_states']:
            state=frozenset(s['predicates']);y=s['optimal_cost_to_go']
            if not blocks.valid(state,r['objects']) or not isinstance(y,int) or y<0 or (y==0)!=(goal<=state):
                raise ValueError('Bad exact state/label')
            history=trajectory(initial,s['trace_from_initial'],actions)
            if history[-1]!=state:raise ValueError('Bad reachability witness')
            proof=json.loads((out/'solver_runs'/s['proof_call']/'result.json').read_text())
            if proof['status']!='exact' or proof['returncode']!=0 or proof['timeout']:raise ValueError('Unverified label proof')
            plan_text=(out/'solver_runs'/s['proof_call']/'sas_plan').read_text()
            plan=[line.strip()[1:-1] for line in plan_text.splitlines() if line.strip().startswith('(')]
            proof_states=trajectory(frozenset(proof['state']),plan,actions)
            matches=[len(plan)-i for i,value in enumerate(proof_states) if value==state]
            if y not in matches or not goal<=proof_states[-1]:raise ValueError('Label is not an exact optimal suffix')
            m=s['repair_metadata']
            if m['provably_off_every_optimal_trajectory']:
                certificate=m['lower_bound_certificate']
                certified=lower_bound(initial,state)
                if certificate['method']=='initial_optimal_prefix':
                    if path[certificate['index']]!=state:raise ValueError('Bad optimal prefix bound')
                    certified=max(certified,certificate['index'])
                elif certificate['method']=='distance_minus_prefix':
                    distance_proof=json.loads((out/'solver_runs'/certificate['proof']/'result.json').read_text())
                    if distance_proof['status']!='exact' or distance_proof['timeout']:raise ValueError('Unverified distance bound')
                    text=(out/'solver_runs'/certificate['proof']/'sas_plan').read_text()
                    dplan=[line.strip()[1:-1] for line in text.splitlines() if line.strip().startswith('(')]
                    dpath=trajectory(frozenset(distance_proof['state']),dplan,actions)
                    if frozenset(certificate['root'])!=dpath[-1] or not any(s0==initial and len(dplan)-i==certificate['distance'] for i,s0 in enumerate(dpath)):
                        raise ValueError('Incorrect exact initial-to-root distance')
                    prefix=certificate['prefix']
                    if trajectory(frozenset(certificate['root']),prefix,actions)[-1]!=state or trajectory(state,inverse_plan(prefix),actions)[-1]!=frozenset(certificate['root']):
                        raise ValueError('Invalid inverse distance witness')
                    certified=max(certified,certificate['distance']-len(prefix))
                if m['initial_distance_lower_bound']>certified:raise ValueError('Overstated initial-distance lower bound')
                if m['initial_distance_lower_bound']+y<=r['optimal_cost']:raise ValueError('Invalid repair proof inequality')
                count+=1
            states+=1
        if count<16:raise ValueError('Insufficient off-every-optimum coverage')
        off+=count
    if expected_per_size is not None:
        for n in (8,10):
            if sum(len(r['objects'])==n for r in records)!=expected_per_size:raise ValueError('Missing problems')
    return dict(passed=True,problems=len(records),states=states,provably_off_every_optimal_states=off,
        unique_goal_classes=len(owners),cross_split_exact_leakage=0,cross_split_renamed_leakage=0,
        cross_split_logical_state_goal_leakage=0,all_labels_verified_against_optimal_suffixes=True,
        full_state_space_enumerated=False,split_isolation='Stronger goal-equivalence-class holdout, using exact closure and VF2')


def telemetry(out,records,elapsed):
    calls=[json.loads(line) for line in (out/'solver_calls.jsonl').open()] if (out/'solver_calls.jsonl').exists() else []
    result={}
    for n in (8,10):
        rr=[r for r in records if len(r['objects'])==n];cc=[c for c in calls if c['blocks']==n and c['problem_id'] in {r['problem_id'] for r in rr}]
        labels=[s for r in rr for s in r['sampled_states']]
        count=len(labels);seconds=sum(c['seconds'] for c in cc)
        result[str(n)]=dict(problems=len(rr),exact_labels=count,independent_solver_calls=len(cc),
            goal_solver_calls=sum(c['purpose']!='repair_distance_certificate' for c in cc),
            repair_certificate_solver_calls=sum(c['purpose']=='repair_distance_certificate' for c in cc),
            labels_from_optimal_suffix_reuse=sum(s['label_origin']=='optimal_suffix' for s in labels),
            average_solver_seconds_per_independent_call=seconds/len(cc) if cc else None,
            amortized_solver_seconds_per_released_state=seconds/count if count else None,
            timeout_count=sum(c['timeout'] for c in cc),timeout_rate=sum(c['timeout'] for c in cc)/len(cc) if cc else 0,
            exact_labels_per_wall_minute=count/max(elapsed,1e-9)*60,
            estimated_remaining_seconds=(250-len(rr))*elapsed/max(len(records),1)*2 if rr else None)
    return result


def oracle_records(records,out):
    (out/'oracle').mkdir(exist_ok=True)
    rows=[]
    for r in records:
        path=out/'oracle'/(r['problem_id']+'.json')
        if path.exists():rows.append(json.loads(path.read_text()));continue
        layer=blocksworld_layer(r)
        x=np.asarray([[float(p in set(s['predicates'])) for p in r['grounded_predicates']] for s in r['sampled_states']])
        labels=torch.tensor([s['optimal_cost_to_go'] for s in r['sampled_states']],dtype=torch.float64)
        started=time.perf_counter()
        weights,_,lp=solve_action_lp(BoundedLPView(layer,8.),x[labels.numpy()>0],time_limit=60)
        problem=SimpleNamespace(record=r,predicates=tuple(r['grounded_predicates']),states=[frozenset(s['predicates']) for s in r['sampled_states']],labels=labels)
        output,metrics,counts=evaluate_weights(problem,layer,weights,.1)
        action_excess=layer.transition_upper_bounds(output.weights)-layer.action_costs
        if (action_excess>1e-7).any() or any(metrics[k] for k in ('admissibility_violations','consistency_violations','goal_state_violations')):
            raise ValueError('Oracle guarantee check failed')
        row=dict(problem_id=r['problem_id'],blocks=len(r['objects']),metrics=metrics,counts=counts,
            oracle_seconds=time.perf_counter()-started,lp=lp,weight_bounds=[-8,8])
        atomic_json(path,row);rows.append(row)
    from train_potential import mean_stats
    return {str(n):dict(problems=sum(r['blocks']==n for r in rows),
        metrics=mean_stats([r['metrics'] for r in rows if r['blocks']==n]),
        oracle_seconds=sum(r['oracle_seconds'] for r in rows if r['blocks']==n),
        all_solver_statuses_optimal=all(r['lp']['solver_status']==0 for r in rows if r['blocks']==n)) for n in (8,10)}


def protected(source):
    paths=[p for p in Path(source).rglob('*') if p.is_file()]
    paths+=list(Path('planning_dataset').glob('*.py'))+list(Path('configs').rglob('*.yaml'))
    paths+=list(Path('.').glob('*potential*.py'))
    paths+=[Path('experiments/blocksworld_repair_dataset.py'),Path('experiments/oracle_overfit.py')]
    paths += [p for p in Path('potential-runs').rglob('*') if p.is_file() and p.suffix in ('.pt','.safetensors')]
    return {str(p.resolve()):file_hash(p) for p in paths}


def export_release(source,out,records,validation,oracle,manifest):
    hashes={};counts={}
    (out/'small').mkdir(exist_ok=True);(out/'extension').mkdir(exist_ok=True)
    for split in SPLITS:
        old=(Path(source)/'small'/(split+'.jsonl')).read_bytes()
        new=[public_record(r) for r in records if r['split']==split]
        new.sort(key=lambda r:(len(r['objects']),r['problem_id']))
        extension=''.join(json.dumps(r,sort_keys=True)+'\n' for r in new).encode()
        path=out/'small'/(split+'.jsonl');path.write_bytes(old+extension)
        (out/(split+'.jsonl')).write_bytes(old+extension)
        (out/'extension'/(split+'.jsonl')).write_bytes(extension)
        hashes['small/'+split+'.jsonl']=file_hash(path)
        counts[split]=len(old.splitlines())+len(new)
    if counts!=dict(train=1200,validation=150,test=150):raise ValueError(f'Wrong final release counts {counts}')
    # Compatibility is checked using the separate opt-in v2 adapter; old guards stay unchanged.
    from planning_dataset.potential_v2_data import validate_record
    for split in SPLITS:
        for line in (out/'small'/(split+'.jsonl')).open():validate_record(json.loads(line),split)
    validation.update(final_counts=counts,original_split_bytes_preserved_as_prefix=True,
        data_schema_and_constraint_layer_compatible=True,
        existing_v1_loader_compatible=False,
        v1_loader_restrictions='Hard-coded 800/100/100 counts, dataset_version=1.0.0, reverse-bfs labels only',
        four_gpu_v2_adapter='train_potential_v2_distributed.py; original trainer untouched')
    atomic_json(out/'validation_report.json',validation)
    atomic_json(out/'oracle_summary.json',oracle)
    release=dict(version=VERSION,release_status='verified',training_started=False,
        public_data_sha256=hashes,counts=counts,original_release_sha256=file_hash(Path(source)/'release_manifest.json'),
        original_split_sha256={s:file_hash(Path(source)/'small'/(s+'.jsonl')) for s in SPLITS},
        training_inputs=['small/train.jsonl'],held_out_inputs=['small/validation.jsonl','small/test.jsonl'],
        oracle_weights_are_training_targets=False,oracle_objective='Bounded action LP mean raw h over non-goals, replayed clipped metrics',
        config=manifest['config'],source_unchanged=True,full_state_space_enumerated=False)
    atomic_json(out/'release_manifest.json',release)
    text='<html><head><meta charset="utf-8"><title>Blocksworld repair v2</title></head><body><h1>Blocksworld repair v2</h1>'
    text+='<p>1,200 training / 150 validation / 150 test problems. Original 3–6 block splits preserved. 500 new 8/10-block problems, each with 50 exact states. No KEV training started.</p>'
    text+='<h2>Validation</h2><pre>'+html.escape(json.dumps(validation,indent=2))+'</pre><h2>Oracle</h2><pre>'+html.escape(json.dumps(oracle,indent=2))+'</pre>'
    text+='<h2>Training compatibility</h2><p>Use the separate opt-in v2 four-GPU entry point. The original v1 loader is intentionally unchanged and rejects v2.</p></body></html>'
    (out/'summary.html').write_text(text)
    per_problem=[dict(problem_id=r['problem_id'],blocks=len(r['objects']),split=r['split'],states=len(r['sampled_states']),
        optimal_cost=r['optimal_cost'],complete_goal=r['complete_goal'],initial_towers=r['structure']['initial_towers'],
        initial_max_tower_height=r['structure']['initial_max_tower_height'],
        off_every_optimal=sum(s['repair_metadata']['provably_off_every_optimal_trajectory'] for s in r['sampled_states'])) for r in records]
    write_csv(out/'per_problem.csv',per_problem)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',default='blocksworld-repair-v1')
    ap.add_argument('--out',default='blocksworld-repair-v2')
    ap.add_argument('--fd',default='/home/samin/autonomy_stack_ros_humble/fast_downward/fast-downward.py')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--timeout',type=int,default=300)
    ap.add_argument('--memory-mib',type=int,default=2048)
    ap.add_argument('--seed',type=int,default=20261201)
    ap.add_argument('--pilot-only',action='store_true')
    args=ap.parse_args()
    if min(args.workers,args.timeout,args.memory_mib)<=0:ap.error('Positive resource limits required')
    torch.set_num_threads(1)
    out=Path(args.out).resolve();source=Path(args.source).resolve()
    if out==source or source in out.parents:ap.error('Output must be separate from v1')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('records','progress','solver_runs'): (out/name).mkdir(exist_ok=True)
    initialize_cache(out)
    available=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])//1024
    workers=min(args.workers,os.cpu_count() or 1,max(1,(available-4096)//(args.memory_mib+256)))
    atomic_json(out/'resources.json',dict(actual_workers=workers,available_memory_mib=available,per_solver_memory_mib=args.memory_mib,cpu_only=True))
    (out/'unresolved_states.jsonl').touch(exist_ok=True)
    config=dict(version=VERSION,fd=str(Path(args.fd).resolve()),timeout=args.timeout,memory_mib=args.memory_mib,
        seed=args.seed,samples=50,off_min=16,requested_workers=args.workers)
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['config']!=config:ap.error('Resume requires matching generation configuration')
        for path,value in manifest['protected_source_hashes'].items():
            if file_hash(Path(path))!=value:ap.error(f'Protected source changed: {path}')
        if manifest.get('complete'):
            release=json.loads((out/'release_manifest.json').read_text())
            for path,value in release['public_data_sha256'].items():
                if file_hash(out/path)!=value:ap.error(f'Release checksum changed: {path}')
            print(json.dumps(dict(phase='already_complete',solver_calls_repeated=0,release_verified=True)),flush=True)
            return
    else:
        manifest=dict(config=config,protected_source_hashes=protected(source),tasks=[],complete=False)
        atomic_json(manifest_path,manifest)
    print(json.dumps(dict(phase='start',workers=workers,available_memory_mib=available,timeout=args.timeout)),flush=True)
    factory=TaskFactory(source,args.seed,manifest['tasks'])
    start=time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for phase,limit in [('pilot',10),('full',250)]:
                if phase=='full' and args.pilot_only:break
                known={(len(t['objects']),t['size_index']) for t in manifest['tasks']}
                for index in range(limit):
                    for n in (8,10):
                        if (n,index) not in known:
                            task=factory.make(n,index);manifest['tasks'].append(task);known.add((n,index))
                            atomic_json(manifest_path,manifest)
                tasks=[t for t in manifest['tasks'] if t['size_index']<limit]
                futures={pool.submit(build_problem,t,config,str(out)):t for t in tasks if not (out/'records'/(t['problem_id']+'.json')).exists()}
                print(json.dumps(dict(phase=phase,problems=len(tasks),pending=len(futures))),flush=True)
                for future in as_completed(futures):
                    record=future.result()
                    count=len(list((out/'records').glob('*.json')))
                    print(json.dumps(dict(phase='completed_problem',problem_id=record['problem_id'],blocks=len(record['objects']),completed=count)),flush=True)
                records=[json.loads((out/'records'/(t['problem_id']+'.json')).read_text()) for t in tasks]
                validation=validate_records(records,out,limit)
                stats=telemetry(out,records,time.perf_counter()-start)
                if phase!='pilot' or not (out/'pilot_report.json').exists():
                    atomic_json(out/(phase+'_report.json'),dict(validation=validation,performance_by_size=stats))
                print(json.dumps(dict(phase=phase+'_validated',performance_by_size=stats)),flush=True)
                if phase=='full':
                    oracle=oracle_records(records,out)
                    export_release(source,out,records,validation,oracle,manifest)
                    manifest['complete']=True;atomic_json(manifest_path,manifest)
    finally:
        for path,value in manifest['protected_source_hashes'].items():
            if file_hash(Path(path))!=value:raise RuntimeError(f'Protected input changed: {path}')
        atomic_json(out/'source_integrity.json',dict(unchanged=True,files=len(manifest['protected_source_hashes'])))
    print(json.dumps(dict(phase='done',complete=manifest['complete'],elapsed_seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':main()
