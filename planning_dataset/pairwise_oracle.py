"""Separate offline Sokoban pairwise oracle; existing linear/inference code is read-only.

P(s)=w@single(s)+v@pair(s), h(s)=max(0,L-P(s)). All physical states
with the conserved box count are enumerated, not only initially reachable states.
An exact top-m robust LP counterpart covers every legal transition. Every fitted
solution is independently checked on all explicit edges. The explicit-edge
cutting-plane solver is also retained for verification and small experiments.
"""
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import csv
import hashlib
from itertools import combinations
import json
import multiprocessing
import os
from pathlib import Path
import resource
import threading
import time
import warnings
import numpy as np
import scipy
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csr_matrix,hstack,vstack
from .sokoban import Board,DOMAIN
from .oracle import metrics
from .pipeline import atomic_json

TOL=1e-7
MODES=('linear','robot_box','box_box','full_pairwise')


def feature_spec(board,mode):
    if mode not in MODES:raise ValueError(mode)
    floor=board.floors;reference=floor[0];k=len(board.goals)
    singles=[('at-robot',cell) for cell in floor]+[('box-at',cell) for cell in floor]
    rb=[];bb=[]
    if mode in ('robot_box','full_pairwise'):
        # Fixed robot count and box count eliminate the reference robot row,
        # reference box column, and one more pair using the total-sum identity.
        rb=[(r,b) for r in floor if r!=reference for b in floor if b!=reference and b!=r]
        if rb:rb.pop()
    if mode in ('box_box','full_pairwise') and k>=2:
        # For i!=reference, B_i B_ref=(k-1)B_i-sum_{j!=i,ref}B_i B_j.
        # Sum of pairs not containing ref = k(k-1)/2-(k-1)B_ref.
        bb=list(combinations([cell for cell in floor if cell!=reference],2))
        if bb:bb.pop()
    return dict(mode=mode,singles=singles,robot_box_pairs=rb,box_box_pairs=bb,reference_cell=reference,
        linear_weights=len(singles),robot_box_weights=len(rb),box_box_weights=len(bb),
        total_weights=len(singles)+len(rb)+len(bb),
        exclusions='static adjacency; clear=1-box; diagonals; robot-robot; robot/box same cell; box-box when k=1; fixed-count pair dependencies')


def feature_matrix(robot,boxes,spec):
    n=len(robot);index={tuple(x):i for i,x in enumerate(spec['singles'])}
    rb_index={tuple(pair):len(index)+i for i,pair in enumerate(spec['robot_box_pairs'])}
    bb_start=len(index)+len(rb_index);bb_index={tuple(pair):bb_start+i for i,pair in enumerate(spec['box_box_pairs'])}
    indptr=array('I',[0]);columns=array('I')
    for r,occupied in zip(robot,boxes):
        active=[index['at-robot',int(r)]]
        active.extend(index['box-at',int(b)] for b in occupied)
        active.extend(rb_index[(int(r),int(b))] for b in occupied if (int(r),int(b)) in rb_index)
        active.extend(bb_index[pair] for pair in combinations(map(int,occupied),2) if pair in bb_index)
        columns.extend(sorted(active));indptr.append(len(columns))
    return csr_matrix((np.ones(len(columns),dtype=np.float64),np.frombuffer(columns,dtype=np.uint32),np.frombuffer(indptr,dtype=np.uint32)),shape=(n,spec['total_weights']))


def full_graph(record,limit=250000):
    meta=record['sokoban'];board=Board(meta['n'],tuple(meta['floors']),tuple(meta['goals']));floor=board.floors;k=len(board.goals)
    combos=list(combinations(floor,k));combo_id={b:i for i,b in enumerate(combos)};order={cell:i for i,cell in enumerate(floor)};free=len(floor)-k
    size=len(combos)*free
    if size>limit:raise ValueError(f'Full legal graph has {size} states, over limit {limit}')
    robots=np.empty(size,dtype=np.int16);boxes=np.empty((size,k),dtype=np.int16)
    def index(state):
        r,b=state;return combo_id[tuple(b)]*free+order[r]-sum(x<r for x in b)
    sources=array('I');targets=array('I')
    for bi,occupied in enumerate(combos):
        allowed=[cell for cell in floor if cell not in occupied]
        for offset,r in enumerate(allowed):
            i=bi*free+offset;robots[i]=r;boxes[i]=occupied
            for _,target in board.successors((r,occupied)):
                sources.append(i);targets.append(index(target))
    source=np.frombuffer(sources,dtype=np.uint32);target=np.frombuffer(targets,dtype=np.uint32)
    goal_ids=np.asarray([index((r,board.goals)) for r in floor if r not in board.goals],dtype=np.int64)
    reverse=csr_matrix((np.ones(len(source),dtype=np.int8),(target,source)),shape=(size,size))
    dist=np.full(size,-1,dtype=np.int32);dist[goal_ids]=0;queue=deque(map(int,goal_ids))
    while queue:
        x=queue.popleft()
        for parent in reverse.indices[reverse.indptr[x]:reverse.indptr[x+1]]:
            if dist[parent]<0:dist[parent]=dist[x]+1;queue.append(int(parent))
    # Map all finite regression samples independently and validate exact labels.
    sample_ids=[];labels=[];seen=set()
    for sample in record['sampled_states']:
        atoms=set(sample['predicates']);r=[cell for cell in floor if 'at-robot '+board.name(cell) in atoms]
        occupied=tuple(cell for cell in floor if 'box-at '+board.name(cell) in atoms)
        state=(r[0],occupied) if len(r)==1 else None
        if state is None or not board.valid(state) or atoms!=board.atoms(state):raise ValueError('Invalid sampled state')
        i=index(state);label=sample['optimal_cost_to_go']
        if i in seen or type(label)!=int or dist[i]<0 or label!=dist[i]:raise ValueError('Duplicate/inexact/infinite label')
        seen.add(i);sample_ids.append(i);labels.append(label)
    initial=(meta['initial'][0],tuple(meta['initial'][1]))
    if record['domain_pddl']!=DOMAIN or record['problem_pddl']!=board.problem(record['problem_id'],initial) or dist[index(initial)]!=record['optimal_cost']:
        raise ValueError('Original PDDL/optimal cost mismatch')
    # Seed exact constraints along optimal paths: this bounds every sampled raw
    # heuristic by its known path length without constraining learned costs to labels.
    # They are genuine transitions selected using offline BFS, not label inequalities.
    outgoing=csr_matrix((np.arange(len(source))+1,(source,target)),shape=(size,size))
    seed=set()
    for start in sample_ids:
        node=start
        while dist[node]>0:
            ids=outgoing.data[outgoing.indptr[node]:outgoing.indptr[node+1]]-1
            edge=next(int(e) for e in ids if dist[target[e]]==dist[node]-1)
            seed.add(edge);node=int(target[edge])
    return dict(board=board,robot=robots,boxes=boxes,source=source,target=target,goal_ids=goal_ids,dist=dist,
        sampled=np.asarray(sample_ids,dtype=np.int64),labels=np.asarray(labels,dtype=float),seed_edges=seed)


def rss_mib():
    try:
        line=next(l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:'))
        return int(line.split()[1])/1024
    except (OSError,StopIteration):return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


class MemoryWindow:
    def __enter__(self):
        self.start=rss_mib();self.peak=self.start;self.stop=threading.Event()
        def monitor():
            while not self.stop.wait(.01):self.peak=max(self.peak,rss_mib())
        self.thread=threading.Thread(target=monitor,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.peak=max(self.peak,rss_mib());self.stop.set();self.thread.join()


def solve_model_edges(graph,mode,time_limit=180,batch_size=4000,max_iterations=250,initial_spread=1000):
    started=time.perf_counter();deadline=started+time_limit;spec=feature_spec(graph['board'],mode)
    source,target=graph['source'],graph['target'];nedge=len(source);history=[]
    with MemoryWindow() as memory:
        feature_start=time.perf_counter();X=feature_matrix(graph['robot'],graph['boxes'],spec);feature_s=time.perf_counter()-feature_start
        sample=X[graph['sampled']];goals=X[graph['goal_ids']]
        c=np.r_[np.asarray(sample.mean(axis=0)).ravel(),-1.]
        goal_constraints=hstack([-goals,csr_matrix(np.ones((len(graph['goal_ids']),1)))],format='csr')
        # A reproducible spread of constraints stabilizes the initial restricted LP.
        active=set(graph['seed_edges'])|set(map(int,np.linspace(0,nedge-1,min(initial_spread,nedge))))
        lp_seconds=0.;assembly_seconds=0.;iterations=0
        for iteration in range(max_iterations):
            remaining=deadline-time.perf_counter()
            if remaining<=0:raise TimeoutError(f'{mode}: total model deadline {time_limit}s')
            build=time.perf_counter();ids=np.asarray(sorted(active),dtype=np.int64)
            # Exact context-dependent single AND pair changes. No action-only approximation.
            delta=X[target[ids]]-X[source[ids]]
            A=vstack([hstack([delta,csr_matrix((len(ids),1))]),goal_constraints],format='csr')
            b=np.r_[np.ones(len(ids)),np.zeros(goals.shape[0])];assembly_seconds+=time.perf_counter()-build
            solve_start=time.perf_counter()
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
                result=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None)]*len(c),method='highs',options=dict(time_limit=max(.001,deadline-time.perf_counter()),threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            lp_seconds+=time.perf_counter()-solve_start
            if not result.success or result.status!=0:raise RuntimeError(f'{mode} LP not optimal: {result.status} {result.message}')
            potential=np.asarray(X@result.x[:-1]).ravel();excess=potential[target]-potential[source]-1
            violating=np.flatnonzero(excess>TOL)
            history.append(dict(iteration=iteration,active_edges=len(active),violated_edges=len(violating),max_excess=float(np.maximum(excess,0).max(initial=0)),objective=float(-result.fun),simplex_iterations=int(result.nit)))
            iterations+=int(result.nit)
            if not len(violating):break
            candidates=[int(i) for i in violating if int(i) not in active]
            if not candidates:raise ValueError('Numerically infeasible active constraints')
            candidates=np.asarray(candidates,dtype=np.int64)
            if len(candidates)>batch_size:candidates=candidates[np.argpartition(excess[candidates],-batch_size)[-batch_size:]]
            active.update(map(int,candidates))
        else:raise RuntimeError(f'{mode}: cutting-plane iteration limit')
        bound=float(result.x[-1]);raw=bound-potential;h=np.maximum(0,raw);dist=graph['dist'];finite=dist>=0
        raw_excess=raw[source]-raw[target]-1;clip_excess=h[source]-h[target]-1
        goal_raw=bound-np.asarray(goals@result.x[:-1]).ravel()
        checks=dict(raw_consistency_violations=int(np.sum(raw_excess>TOL)),consistency_violations=int(np.sum(clip_excess>TOL)),
            admissibility_violations=int(np.sum(h[finite]-dist[finite]>TOL)),goal_zero_violations=int(np.sum(np.maximum(0,goal_raw)>TOL)),
            lp_constraint_violations=int(np.sum(A@result.x-b>TOL)),max_raw_consistency_excess=float(np.maximum(raw_excess,0).max(initial=0)),
            max_consistency_excess=float(np.maximum(clip_excess,0).max(initial=0)),max_admissibility_excess=float(np.maximum(h[finite]-dist[finite],0).max(initial=0)),
            max_goal_heuristic=float(np.maximum(0,goal_raw).max(initial=0)),legal_transitions=nedge,
            transitions_touching_deadlocks=int(np.sum((dist[source]<0)|(dist[target]<0))),legal_states=len(dist),solvable_states=int(finite.sum()),deadlock_states=int((~finite).sum()))
        if any(checks[k] for k in ['raw_consistency_violations','consistency_violations','admissibility_violations','goal_zero_violations','lp_constraint_violations']):raise ValueError(f'Invalid oracle: {checks}')
        sampled=graph['sampled'];m=metrics(h[sampled],dist[sampled]);m['mse']=m['squared_error_sum']/m['states']
        if abs(raw[sampled].mean()+result.fun)>TOL:raise ValueError('Objective mismatch')
        output=dict(mode=mode,feature_spec=spec,weights=result.x[:-1].tolist(),goal_potential_lower_bound=bound,
            objective=float(-result.fun),metrics=m,checks=checks,sample_predictions=h[sampled].tolist(),sample_raw_predictions=raw[sampled].tolist(),
            solver_status=int(result.status),cutting_plane_iterations=len(history),total_simplex_iterations=iterations,active_transition_constraints=len(active),
            lp_seconds=lp_seconds,assembly_seconds=assembly_seconds,feature_construction_seconds=feature_s,elapsed_s=time.perf_counter()-started,
            cutting_plane_history=history,full_lp_optimality_certified=True)
    output['observed_peak_rss_mib']=memory.peak;output['rss_before_model_mib']=memory.start
    output['observed_rss_increase_mib']=max(0.,memory.peak-memory.start)
    return output



def compact_transition_constraints(board,spec):
    """Exact all-state consistency using top-m subset sums, not a relaxation.

    Each grounded move/push changes pair potential by a fixed linear term plus
    a linear contribution for every other box. For m remaining boxes the worst
    legal transition is the sum of the m largest coefficients. Its exact LP
    epigraph is m*tau + sum(u_j), u_j>=c_j-tau, u_j>=0.
    """
    primary=spec['total_weights'];single={tuple(v):i for i,v in enumerate(spec['singles'])}
    rb={tuple(v):spec['linear_weights']+i for i,v in enumerate(spec['robot_box_pairs'])}
    bbstart=spec['linear_weights']+len(rb);bb={tuple(v):bbstart+i for i,v in enumerate(spec['box_box_pairs'])}
    rows=[];bounds=[(None,None)]*(primary+1);k=len(board.goals);grounded=0
    def add_term(expr,column,value):
        if column is not None:
            expr[column]=expr.get(column,0.)+value
            if not expr[column]:del expr[column]
    def pair_term(expr,kind,a,b,sign):
        add_term(expr,(rb if kind=='rb' else bb).get((a,b) if kind=='rb' else tuple(sorted((a,b)))),sign)
    def constrain(base,coefficients,m):
        if not m or not any(coefficients):rows.append((base,1.));return
        if m==1:
            for coefficient in coefficients:
                expr=base.copy()
                for column,value in coefficient.items():add_term(expr,column,value)
                rows.append((expr,1.))
            return
        tau=len(bounds);bounds.append((None,None));core=base.copy();add_term(core,tau,m)
        for coefficient in coefficients:
            u=len(bounds);bounds.append((0,None));add_term(core,u,1.)
            inequality=coefficient.copy();add_term(inequality,tau,-1.);add_term(inequality,u,-1.)
            rows.append((inequality,0.))
        rows.append((core,1.))
    for (a,d),b in board.links.items():
        base={single['at-robot',b]:1.,single['at-robot',a]:-1.};coefficients=[]
        for other in board.floors:
            if other in (a,b):continue
            coefficient={};pair_term(coefficient,'rb',b,other,1);pair_term(coefficient,'rb',a,other,-1);coefficients.append(coefficient)
        constrain(base,coefficients,k);grounded+=1
        c=board.links.get((b,d))
        if c is None:continue
        base={single['at-robot',b]:1.,single['at-robot',a]:-1.,single['box-at',c]:1.,single['box-at',b]:-1.}
        pair_term(base,'rb',b,c,1);pair_term(base,'rb',a,b,-1)
        coefficients=[]
        for other in board.floors:
            if other in (a,b,c):continue
            coefficient={}
            pair_term(coefficient,'rb',b,other,1);pair_term(coefficient,'rb',a,other,-1)
            pair_term(coefficient,'bb',c,other,1);pair_term(coefficient,'bb',b,other,-1)
            coefficients.append(coefficient)
        constrain(base,coefficients,k-1);grounded+=1
    row_ids=[];columns=[];data=[];rhs=[]
    for i,(expr,b) in enumerate(rows):
        for column,value in expr.items():row_ids.append(i);columns.append(column);data.append(value)
        rhs.append(b)
    matrix=csr_matrix((data,(row_ids,columns)),shape=(len(rows),len(bounds)),dtype=float)
    return matrix,np.asarray(rhs),bounds,grounded


def solve_model(graph,mode,time_limit=180,batch_size=4000,**unused):
    started=time.perf_counter();spec=feature_spec(graph['board'],mode);primary=spec['total_weights']
    with MemoryWindow() as memory:
        t=time.perf_counter();X=feature_matrix(graph['robot'],graph['boxes'],spec);feature_s=time.perf_counter()-t
        sample=X[graph['sampled']];goals=X[graph['goal_ids']]
        t=time.perf_counter();transition,rhs,bounds,grounded=compact_transition_constraints(graph['board'],spec)
        extra=len(bounds)-primary-1
        G=hstack([-goals,csr_matrix(np.ones((goals.shape[0],1))),csr_matrix((goals.shape[0],extra))],format='csr')
        A=vstack([transition,G],format='csr');b=np.r_[rhs,np.zeros(goals.shape[0])]
        objective=np.r_[np.asarray(sample.mean(axis=0)).ravel(),-1.,np.zeros(extra)];assembly_s=time.perf_counter()-t
        t=time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
            result=linprog(objective,A_ub=A,b_ub=b,bounds=bounds,method='highs',options=dict(time_limit=time_limit,threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        lp_s=time.perf_counter()-t
        if not result.success or result.status!=0:raise RuntimeError(f'{mode} exact compact LP failed: {result.status} {result.message}')
        weights=result.x[:primary];bound=float(result.x[primary]);potential=np.asarray(X@weights).ravel();raw=bound-potential;h=np.maximum(0,raw)
        source,target,dist=graph['source'],graph['target'],graph['dist'];finite=dist>=0
        raw_excess=raw[source]-raw[target]-1;clipped_excess=h[source]-h[target]-1
        goal_raw=bound-np.asarray(goals@weights).ravel()
        checks=dict(raw_consistency_violations=int(np.sum(raw_excess>TOL)),consistency_violations=int(np.sum(clipped_excess>TOL)),
            admissibility_violations=int(np.sum(h[finite]-dist[finite]>TOL)),goal_zero_violations=int(np.sum(np.maximum(0,goal_raw)>TOL)),
            lp_constraint_violations=int(np.sum(A@result.x-b>TOL)),max_raw_consistency_excess=float(np.maximum(raw_excess,0).max(initial=0)),
            max_consistency_excess=float(np.maximum(clipped_excess,0).max(initial=0)),max_admissibility_excess=float(np.maximum(h[finite]-dist[finite],0).max(initial=0)),
            max_goal_heuristic=float(np.maximum(0,goal_raw).max(initial=0)),legal_transitions=len(source),
            transitions_touching_deadlocks=int(np.sum((dist[source]<0)|(dist[target]<0))),legal_states=len(dist),solvable_states=int(finite.sum()),deadlock_states=int((~finite).sum()))
        if any(checks[key] for key in ['raw_consistency_violations','consistency_violations','admissibility_violations','goal_zero_violations','lp_constraint_violations']):raise ValueError(f'Full transition verification failed: {checks}')
        idx=graph['sampled'];m=metrics(h[idx],dist[idx]);m['mse']=m['squared_error_sum']/m['states']
        if abs(raw[idx].mean()+result.fun)>TOL:raise ValueError('Objective mismatch')
        output=dict(mode=mode,feature_spec=spec,weights=weights.tolist(),goal_potential_lower_bound=bound,objective=float(-result.fun),metrics=m,checks=checks,
            sample_predictions=h[idx].tolist(),sample_raw_predictions=raw[idx].tolist(),solver_status=int(result.status),total_simplex_iterations=int(result.nit),
            lp_seconds=lp_s,assembly_seconds=assembly_s,feature_construction_seconds=feature_s,elapsed_s=time.perf_counter()-started,
            exact_compact_constraints=A.shape[0],lp_auxiliary_variables=extra,grounded_actions=grounded,
            constraint_method='Exact top-m robust counterpart for every legal transition; all edges independently verified',full_lp_optimality_certified=True,
            cutting_plane_iterations=0)
    output['observed_peak_rss_mib']=memory.peak;output['rss_before_model_mib']=memory.start;output['observed_rss_increase_mib']=max(0.,memory.peak-memory.start)
    return output


def run_problem(args):
    dataset,descriptor,out,time_limit,graph_limit,batch_size=args
    path=Path(dataset)/'records'/(descriptor['problem_id']+'.json');record=json.loads(path.read_text())
    started=time.perf_counter();graph=full_graph(record,graph_limit);graph_s=time.perf_counter()-started
    baseline=json.loads((Path('sokoban-oracle-results/records')/(record['problem_id']+'.json')).read_text())
    models={}
    for mode in MODES:
        print(f'Start {record["problem_id"]} {mode}',flush=True)
        try:
            models[mode]=solve_model(graph,mode,time_limit,batch_size)
            atomic_json(Path(out)/'models'/(record['problem_id']+'-'+mode+'.json'),models[mode])
            print(f'Done {record["problem_id"]} {mode}: LP {models[mode]["lp_seconds"]:.2f}s, verified full graph',flush=True)
        except Exception as exc:
            models[mode]=dict(mode=mode,error=str(exc),full_lp_optimality_certified=False)
            atomic_json(Path(out)/'models'/(record['problem_id']+'-'+mode+'.json'),models[mode])
            print('Failed',record['problem_id'],mode,str(exc),flush=True)
    if models['linear'].get('full_lp_optimality_certified'):
        diff=models['linear']['objective']-baseline['solutions']['exact']['lp']['objective']
        if abs(diff)>1e-6:raise ValueError(f'Reduced linear objective differs from existing baseline: {diff}')
    # Objective monotonicity is mandatory; ratio/MAE monotonicity is not implied.
    for small,big in [('linear','robot_box'),('linear','box_box'),('robot_box','full_pairwise'),('box_box','full_pairwise')]:
        a,b=models[small],models[big]
        if a.get('full_lp_optimality_certified') and b.get('full_lp_optimality_certified') and a['objective']>b['objective']+1e-6:raise ValueError('Nested model objective regression')
    row=dict(problem_id=record['problem_id'],n=record['sokoban']['n'],boxes=record['sokoban']['boxes'],optimal_cost=record['optimal_cost'],
        graph_construction_s=graph_s,elapsed_s=time.perf_counter()-started,models=models,
        existing_linear=baseline['modes']['exact_oracle'],existing_linear_objective=baseline['solutions']['exact']['lp']['objective'])
    atomic_json(Path(out)/'records'/(record['problem_id']+'.json'),row)
    return row


def aggregate(rows):
    output={}
    for mode in MODES:
        valid=[r['models'][mode] for r in rows if r['models'][mode].get('full_lp_optimality_certified')]
        if not valid:output[mode]=dict(problems=0);continue
        total=sum(v['metrics']['states'] for v in valid);non=sum(v['metrics']['non_goal_states'] for v in valid)
        output[mode]=dict(problems=len(valid),sampled_states=total,
            tightness=sum(v['metrics']['tightness_sum'] for v in valid)/non,
            mae=sum(v['metrics']['absolute_error_sum'] for v in valid)/total,
            rmse=(sum(v['metrics']['squared_error_sum'] for v in valid)/total)**.5,
            zero_non_goal_frequency=sum(v['metrics']['zero_non_goal_count'] for v in valid)/non,
            total_weights=sum(v['feature_spec']['total_weights'] for v in valid),
            min_weights=min(v['feature_spec']['total_weights'] for v in valid),max_weights=max(v['feature_spec']['total_weights'] for v in valid),
            total_pair_weights=sum(v['feature_spec']['robot_box_weights']+v['feature_spec']['box_box_weights'] for v in valid),
            summed_lp_seconds=sum(v['lp_seconds'] for v in valid),summed_model_seconds=sum(v['elapsed_s'] for v in valid),
            max_observed_worker_rss_mib=max(v['observed_peak_rss_mib'] for v in valid),
            violations={k:sum(v['checks'][k] for v in valid) for k in ['raw_consistency_violations','consistency_violations','admissibility_violations','goal_zero_violations','lp_constraint_violations']})
    ms=[r['existing_linear']['metrics'] for r in rows];total=sum(m['states'] for m in ms);non=sum(m['non_goal_states'] for m in ms)
    output['existing_linear']=dict(problems=len(rows),tightness=sum(m['tightness_sum'] for m in ms)/non,mae=sum(m['absolute_error_sum'] for m in ms)/total,
        rmse=(sum(m['squared_error_sum'] for m in ms)/total)**.5,zero_non_goal_frequency=sum(m['zero_non_goal_count'] for m in ms)/non)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('sokoban-1000'))
    parser.add_argument('--selection',type=Path,default=Path('sokoban-oracle-pilot-final/manifest.json'))
    parser.add_argument('--out',type=Path,default=Path('pairwise-oracle-pilot'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--lp-time-limit',type=float,default=180)
    parser.add_argument('--graph-limit',type=int,default=250000)
    parser.add_argument('--cut-batch',type=int,default=4000,help='Retained for explicit-edge helper compatibility; compact solver does not use it')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args();out=args.out.resolve()
    if min(args.workers,args.lp_time_limit,args.graph_limit,args.cut_batch)<=0:parser.error('Limits must be positive')
    if out.exists() and any(out.iterdir()):parser.error('Choose a fresh output directory')
    if out==args.dataset.resolve() or args.dataset.resolve() in out.parents:parser.error('Output must be separate from dataset')
    out.mkdir(parents=True,exist_ok=True)
    for sub in ['models','records']:(out/sub).mkdir()
    selected=json.loads(args.selection.read_text())['selected']
    if args.limit is not None:selected=selected[:args.limit]
    atomic_json(out/'manifest.json',dict(selected=selected,dataset=str(args.dataset.resolve()),workers=args.workers,
        lp_time_limit=args.lp_time_limit,graph_limit=args.graph_limit,cut_batch=args.cut_batch,
        objective='maximize mean sampled unclipped L-P(s); exact goal bound; unrestricted signed weights',
        constraint_universe='Every legal transition on all physical states with fixed box count, including unreachable states and deadlocks'))
    started=time.perf_counter();rows=[];failures=[]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run_problem,(str(args.dataset.resolve()),descriptor,str(out),args.lp_time_limit,args.graph_limit,args.cut_batch)):descriptor for descriptor in selected}
            for future in as_completed(futures):
                descriptor=futures[future]
                try:rows.append(future.result());print('Completed',len(rows),'/',len(selected),flush=True)
                except Exception as exc:failures.append(dict(problem_id=descriptor['problem_id'],error=str(exc)));print('Problem failed',str(exc),flush=True)
    finally:
        rows.sort(key=lambda r:r['problem_id'])
        with (out/'results.jsonl').open('w') as stream:
            for row in rows:stream.write(json.dumps(row,sort_keys=True)+'\n')
        complete=len(rows)==len(selected) and all(m.get('full_lp_optimality_certified') for r in rows for m in r['models'].values())
        summary=dict(complete=complete,problems=len(rows),requested_problems=len(selected),failures=failures,elapsed_s=time.perf_counter()-started,
            tolerance=TOL,workers=args.workers,numpy_version=np.__version__,scipy_version=scipy.__version__,
            all=aggregate(rows) if rows else {},by_configuration={f'{n}x{n}-{k}box':aggregate([r for r in rows if (r['n'],r['boxes'])==(n,k)]) for n,k in [(5,1),(5,2),(6,2),(6,3)] if any((r['n'],r['boxes'])==(n,k) for r in rows)})
        atomic_json(out/'summary.json',summary)
    print(json.dumps(summary['all'],indent=2));return int(not complete)

if __name__=='__main__':raise SystemExit(main())
