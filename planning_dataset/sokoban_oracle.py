"""Offline exact/conservative Sokoban oracle and constraint-layer experiment.

All enumeration/LP code lives here, never in the inference layer. Dead states
have distance -1 internally and are masked from every finite-label error metric.
"""
from array import array
from collections import deque,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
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
import torch
from .constraints import sokoban_layer
from .sokoban import Board,DOMAIN,GraphLimit,layout_key,layout_split
from .oracle import metrics
from .pipeline import atomic_json

TOL=1e-7


def difficulty(cost):return 'easy_1_5' if cost<=5 else 'medium_6_12' if cost<=12 else 'hard_13_plus'


def context(record,limit=250000):
    """Compact full forward graph; retain every edge, even from/to deadlocks."""
    meta=record['sokoban'];board=Board(meta['n'],tuple(meta['floors']),tuple(meta['goals']))
    initial=(meta['initial'][0],tuple(meta['initial'][1]));layer=sokoban_layer(record)
    if record['domain_pddl']!=DOMAIN or record['problem_pddl']!=board.problem(record['problem_id'],initial):raise ValueError('PDDL mismatch')
    if record['initial_state']!=sorted(board.atoms(initial)):raise ValueError('Initial feature mismatch')
    actions=layer.grounded_actions;action_index={a.name:i for i,a in enumerate(actions)}
    if not torch.equal(layer.action_effect_matrix,layer.fixed_effect_matrix) or layer.uncertain_add_matrix.count_nonzero() or layer.uncertain_delete_matrix.count_nonzero():raise ValueError('Unsound effect invariants')
    states=[initial];index={initial:0};sources=array('I');targets=array('I');action_ids=array('I')
    cursor=0
    while cursor<len(states):
        s=states[cursor]
        if not board.valid(s):raise ValueError('Invalid reachable state')
        for action,target in board.successors(s):
            if target not in index:
                if len(states)>=limit:raise GraphLimit(f'Oracle validation exceeds {limit} reachable states')
                index[target]=len(states);states.append(target)
            sources.append(cursor);targets.append(index[target]);action_ids.append(action_index[action])
        cursor+=1
    source=np.frombuffer(sources,dtype=np.uint32);target=np.frombuffer(targets,dtype=np.uint32);ids=np.frombuffer(action_ids,dtype=np.uint32)
    size=len(states);pred=record['grounded_predicates'];pindex={p:i for i,p in enumerate(pred)}
    base=np.zeros(len(pred),dtype=np.int8)
    for atom in board.static:base[pindex[atom]]=1
    for cell in board.floors:base[pindex['clear '+board.name(cell)]]=1
    features=np.tile(base,(size,1))
    for i,(robot,boxes) in enumerate(states):
        features[i,pindex['at-robot '+board.name(robot)]]=1
        for cell in boxes:
            features[i,pindex['box-at '+board.name(cell)]]=1;features[i,pindex['clear '+board.name(cell)]]=0
    # Verify every compact edge against the grounded STRIPS model, chunked to bound memory.
    pre=np.asarray([[int(atom in a.pre) for atom in pred] for a in actions],dtype=np.int8)
    delta=layer.action_effect_matrix.numpy().astype(np.int8)
    for offset in range(0,len(source),4096):
        sl=slice(offset,offset+4096);a=features[source[sl]];b=features[target[sl]]
        if not np.all(a>=pre[ids[sl]]) or not np.array_equal(b-a,delta[ids[sl]]):raise ValueError('Illegal grounded transition')
    goal_indices=np.asarray([i for i,s in enumerate(states) if board.goal(s)],dtype=np.int64)
    reverse=csr_matrix((np.ones(len(source),dtype=np.int8),(target,source)),shape=(size,size))
    dist=np.full(size,-1,dtype=np.int32);dist[goal_indices]=0;queue=deque(map(int,goal_indices))
    while queue:
        x=queue.popleft()
        for prior in reverse.indices[reverse.indptr[x]:reverse.indptr[x+1]]:
            if dist[prior]<0:dist[prior]=dist[x]+1;queue.append(int(prior))
    if dist[0]!=record['optimal_cost']:raise ValueError('Initial optimal cost mismatch')
    # All physically legal goal completions, even if some are unreachable from the original initial state.
    goal_features=np.asarray([[float(p in board.atoms((robot,board.goals))) for p in pred] for robot in board.floors if robot not in board.goals])
    sampled=[];seen=set()
    for sample in record['sampled_states']:
        atoms=set(sample['predicates']);robot=[cell for cell in board.floors if 'at-robot '+board.name(cell) in atoms]
        boxes=tuple(cell for cell in board.floors if 'box-at '+board.name(cell) in atoms)
        state=(robot[0],boxes) if len(robot)==1 else None
        if state not in index or not board.valid(state) or atoms!=board.atoms(state):raise ValueError('Invalid sampled state')
        i=index[state]
        if i in seen:raise ValueError('Duplicate sampled state')
        seen.add(i);sampled.append(i)
        if type(sample['optimal_cost_to_go'])!=int or dist[i]<0 or dist[i]!=sample['optimal_cost_to_go']:raise ValueError('Inexact or infinite sampled label')
    deadlock_validation={}
    if '_deadlocks' in record:
        sidecar=record['_deadlocks'];stored=sidecar['unsolvable_states'];seen_dead=set()
        for item in stored:
            value=item if sidecar['complete'] else item['state']
            state=(value[0],tuple(value[1]))
            if state not in index or dist[index[state]]>=0 or state in seen_dead:raise ValueError('Invalid deadlock sidecar membership')
            seen_dead.add(state)
        if sidecar['complete'] and len(seen_dead)!=np.sum(dist<0):raise ValueError('Incomplete deadlock sidecar')
        unknown=sidecar.get('unverified_states',[])
        deadlock_validation=dict(stored_deadlocks_verified=len(seen_dead),sidecar_complete=sidecar['complete'],
            previously_unverified_now_proven_unsolvable=int(sum(dist[index[(v[0],tuple(v[1]))]]<0 for v in unknown)))
    return dict(deadlock_validation=deadlock_validation,board=board,layer=layer,states=states,index=index,features=features,source=source,target=target,dist=dist,
                goal_indices=goal_indices,goal_features=goal_features,sampled=np.asarray(sampled,dtype=np.int64))


def solve_lp(record,layer,sampled_features,goal_features=None,mode='exact',time_limit=60):
    p=len(record['grounded_predicates']);mean=sampled_features.mean(axis=0)
    D=csr_matrix(layer.action_effect_matrix.numpy());start=time.perf_counter()
    if mode=='exact':
        if goal_features is None:raise ValueError('Exact goal completions required')
        matrix=vstack([hstack([D,csr_matrix((D.shape[0],1))]),hstack([csr_matrix(-goal_features),csr_matrix(np.ones((len(goal_features),1)))])],format='csr')
        rhs=np.r_[np.ones(D.shape[0]),np.zeros(len(goal_features))];objective=np.r_[mean,-1.]
        bounds=[(None,None)]*(p+1)
    else:
        unknown=np.flatnonzero(layer.goal_unknown.numpy());k=len(unknown);r=np.arange(k)
        links=csr_matrix((np.r_[-np.ones(k),np.ones(k)],(np.r_[r,r],np.r_[unknown,p+r])),shape=(k,p+k))
        matrix=vstack([hstack([D,csr_matrix((D.shape[0],k))]),links],format='csr')
        rhs=np.r_[np.ones(D.shape[0]),np.zeros(k)]
        objective=np.r_[mean-layer.goal_true.numpy(),-np.ones(k)];bounds=[(None,None)]*p+[(None,0)]*k
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
        result=linprog(objective,A_ub=matrix,b_ub=rhs,bounds=bounds,method='highs',options=dict(time_limit=time_limit,threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not result.success or result.status!=0:raise RuntimeError(f'{mode} LP not optimal: {result.message}')
    w=result.x[:p];bound=float(result.x[-1]) if mode=='exact' else float(layer.goal_bound(torch.tensor(w,dtype=torch.float64)))
    raw=bound-sampled_features@w
    if abs(raw.mean()+result.fun)>TOL:raise ValueError('LP objective/bound mismatch')
    return w,bound,dict(status=int(result.status),iterations=int(result.nit),objective=float(-result.fun),elapsed_s=time.perf_counter()-start,
        max_constraint_excess=float(np.maximum(matrix@result.x-rhs,0).max(initial=0)))


def optimize_conservative(record):
    layer=sokoban_layer(record);pred=record['grounded_predicates']
    x=np.asarray([[float(p in s['predicates']) for p in pred] for s in record['sampled_states']])
    w,bound,lp=solve_lp(record,layer,x,mode='conservative')
    w=torch.tensor(w,dtype=torch.float64);out=layer(w,torch.tensor(x,dtype=torch.float64))
    return layer,w,out,lp


def evaluate(ctx,w,bound,tolerance=TOL):
    features=ctx['features'];raw=bound-np.einsum('ij,j->i',features,w,dtype=np.float64,casting='unsafe',optimize=False);h=np.maximum(0,raw);dist=ctx['dist'];solvable=dist>=0
    source,target=ctx['source'],ctx['target']
    clipped_excess=h[source]-h[target]-1;raw_excess=raw[source]-raw[target]-1
    goals=np.maximum(0,bound-ctx['goal_features']@w)
    checks=dict(consistency_violations=int(np.sum(clipped_excess>tolerance)),raw_consistency_violations=int(np.sum(raw_excess>tolerance)),
        admissibility_violations=int(np.sum(h[solvable]-dist[solvable]>tolerance)),goal_zero_violations=int(np.sum(goals>tolerance)),
        max_consistency_excess=float(np.maximum(clipped_excess,0).max(initial=0)),max_goal_heuristic=float(goals.max(initial=0)),
        verified_transitions=len(source),transitions_touching_deadlocks=int(np.sum((dist[source]<0)|(dist[target]<0))),
        finite_graph_states=int(solvable.sum()),deadlock_states=int((~solvable).sum()))
    if any(checks[k] for k in ['consistency_violations','raw_consistency_violations','admissibility_violations','goal_zero_violations']):raise ValueError(f'Heuristic violates guarantees: {checks}')
    idx=ctx['sampled'];m=metrics(h[idx],dist[idx],tolerance);m['mse']=m['squared_error_sum']/m['states']
    return dict(metrics=m,checks=checks,graph_metrics=metrics(h[solvable],dist[solvable],tolerance)),h[idx]


def _fit_problem(record,time_limit=60,tolerance=TOL,graph_limit=250000):
    torch.set_num_threads(1);start=time.perf_counter();ctx=context(record,graph_limit);layer=ctx['layer'];x=ctx['features'][ctx['sampled']]
    row=dict(problem_id=record['problem_id'],n=record['sokoban']['n'],boxes=record['sokoban']['boxes'],difficulty=difficulty(record['optimal_cost']),
        optimal_cost=record['optimal_cost'],split=record['sokoban']['split'],layout_key=record['sokoban']['layout_key'],modes={},solutions={})
    setup=time.perf_counter()-start
    for mode in ['exact','conservative']:
        w,bound,lp=solve_lp(record,layer,x,ctx['goal_features'],mode,time_limit)
        result,reference=evaluate(ctx,w,bound,tolerance);row['modes'][mode+'_oracle']=result
        out=layer(torch.tensor(w,dtype=torch.float64),torch.tensor(x,dtype=torch.float64))
        nw=out.weights.detach().numpy();exact_bound=float((ctx['goal_features']@nw).min())
        for label,b in [('layer_exact_bound',exact_bound),('layer_conservative_bound',out.goal_lower_bound.item())]:
            checked,predictions=evaluate(ctx,nw,b,tolerance)
            if label=='layer_conservative_bound' and not np.allclose(predictions,out.heuristic.numpy(),atol=tolerance):raise ValueError('Layer prediction mismatch')
            checked['normalization_scale']=out.scale.item();checked['max_prediction_change_from_oracle']=float(np.abs(predictions-reference).max())
            row['modes'][mode+'_'+label]=checked
        row['solutions'][mode]=dict(weights=dict(zip(record['grounded_predicates'],map(float,w))),goal_bound=bound,lp=lp,
            sample_predictions=reference.tolist(),normalization_scale=out.scale.item())
    # Validate original deadlock classifications without changing source artifacts.
    row['validation']=dict(reachable_states=len(ctx['states']),solvable_states=int(np.sum(ctx['dist']>=0)),deadlock_states=int(np.sum(ctx['dist']<0)),
        verified_legal_transitions=len(ctx['source']),finite_labels=len(ctx['sampled']),setup_and_graph_s=setup,invalid_states=0,label_mismatches=0,**ctx['deadlock_validation'])
    row['elapsed_s']=time.perf_counter()-start;row['worker_lifetime_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return row



def current_rss_mib():
    try:
        line=next(line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
        return int(line.split()[1])/1024
    except (OSError,StopIteration):return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def fit_problem(record,time_limit=60,tolerance=TOL,graph_limit=250000):
    peak=[current_rss_mib()];stop=threading.Event()
    def sample():
        while not stop.wait(.01):peak[0]=max(peak[0],current_rss_mib())
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    try:
        row=_fit_problem(record,time_limit,tolerance,graph_limit)
    finally:
        peak[0]=max(peak[0],current_rss_mib());stop.set();thread.join()
    row['observed_worker_peak_rss_mib_during_problem']=peak[0]
    return row


def resources(rows):
    if not rows:return dict(problems=0)
    return dict(problems=len(rows),mean_problem_s=float(np.mean([r['elapsed_s'] for r in rows])),
        summed_problem_s=sum(r['elapsed_s'] for r in rows),
        mean_graph_validation_s=float(np.mean([r['validation']['setup_and_graph_s'] for r in rows])),
        summed_exact_lp_s=sum(r['solutions']['exact']['lp']['elapsed_s'] for r in rows),
        summed_conservative_lp_s=sum(r['solutions']['conservative']['lp']['elapsed_s'] for r in rows),
        max_observed_worker_rss_mib=max(r['observed_worker_peak_rss_mib_during_problem'] for r in rows),
        mean_observed_worker_peak_rss_mib=float(np.mean([r['observed_worker_peak_rss_mib_during_problem'] for r in rows])))


def work(args):
    path,out,limit,time_limit=args;record=json.loads(Path(path).read_text())
    artifact_root=Path(path).parents[1];pid=record['problem_id']
    record['_deadlocks']=json.loads((artifact_root/'deadlocks'/(pid+'.json')).read_text())
    row=fit_problem(record,time_limit=time_limit,graph_limit=limit)
    meta=record['sokoban'];board=Board(meta['n'],tuple(meta['floors']),tuple(meta['goals']))
    plan=json.loads((artifact_root/'plans'/(pid+'.json')).read_text())
    if len(plan['actions'])!=record['optimal_cost'] or plan['cost']!=record['optimal_cost']:raise ValueError('Invalid saved plan cost')
    board.replay((meta['initial'][0],tuple(meta['initial'][1])),plan['actions'])
    atomic_json(Path(out)/'records'/(record['problem_id']+'.json'),row)
    return row


def summarize(rr):
    result={}
    for mode in rr[0]['modes'] if rr else []:
        ms=[r['modes'][mode]['metrics'] for r in rr];count=sum(m['states'] for m in ms);non=sum(m['non_goal_states'] for m in ms)
        result[mode]=dict(problems=len(rr),sampled_states=count,non_goal_states=non,tightness=sum(m['tightness_sum'] for m in ms)/non if non else None,
            mae=sum(m['absolute_error_sum'] for m in ms)/count,rmse=(sum(m['squared_error_sum'] for m in ms)/count)**.5,
            zero_non_goal_frequency=sum(m['zero_non_goal_count'] for m in ms)/non if non else None,
            consistency_violations=sum(r['modes'][mode]['checks']['consistency_violations'] for r in rr),
            admissibility_violations=sum(r['modes'][mode]['checks']['admissibility_violations'] for r in rr),
            goal_zero_violations=sum(r['modes'][mode]['checks']['goal_zero_violations'] for r in rr))
    return result


def aggregate(rows):
    by_config={};by_difficulty={}
    for n,k in [(5,1),(5,2),(6,2),(6,3)]:
        rr=[r for r in rows if (r['n'],r['boxes'])==(n,k)];key=f'{n}x{n}-{k}box'
        by_config[key]=summarize(rr)
        by_difficulty[key]={d:summarize([r for r in rr if r['difficulty']==d]) for d in ['easy_1_5','medium_6_12','hard_13_plus']}
    resource_configs={};resource_difficulties={}
    for n,k in [(5,1),(5,2),(6,2),(6,3)]:
        rr=[r for r in rows if (r['n'],r['boxes'])==(n,k)];key=f'{n}x{n}-{k}box'
        resource_configs[key]=resources(rr)
        resource_difficulties[key]={d:resources([r for r in rr if r['difficulty']==d]) for d in ['easy_1_5','medium_6_12','hard_13_plus']}
    return dict(resources_by_configuration=resource_configs,resources_by_configuration_and_difficulty=resource_difficulties,by_configuration=by_config,by_configuration_and_difficulty=by_difficulty,
        by_grid={str(n):summarize([r for r in rows if r['n']==n]) for n in [5,6]})


def rss_pss(pid):
    try:
        lines=Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines();values={l.split(':')[0]:int(l.split()[1]) for l in lines if l.startswith(('Rss:','Pss:'))}
        return values.get('Rss',0)/1024,values.get('Pss',0)/1024
    except (OSError,ValueError):return 0.,0.


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def run_experiment(dataset,out,count=10,workers=2,graph_limit=250000,time_limit=60):
    started=time.perf_counter();dataset=Path(dataset).resolve();out=Path(out).resolve()
    if count<=0 or workers<=0 or graph_limit<=0 or time_limit<=0:raise ValueError('Require positive counts/limits')
    if out==dataset or dataset in out.parents:raise ValueError('Output must be outside dataset')
    # Do not overwrite any old experiment or any non-Sokoban manifest.
    if (out/'results.jsonl').exists() or (out.exists() and any(out.iterdir())):raise ValueError('Choose a fresh empty output directory')
    out.mkdir(parents=True,exist_ok=True);(out/'records').mkdir()
    descriptors=[];source_hashes={};keys=defaultdict(set);seen=set();duplicate_specs=set()
    for split in ['train','validation','test']:
        path=dataset/(split+'.jsonl');source_hashes[split]=hash_file(path)
        with path.open() as stream:
            for line in stream:
                r=json.loads(line);meta=r['sokoban'];pid=r['problem_id'];key=layout_key(meta['n'],meta['floors'])
                if pid in seen or key!=meta['layout_key'] or layout_split(key)!=split:raise ValueError('Duplicate or split leak')
                spec=(meta['n'],tuple(meta['floors']),tuple(meta['goals']),meta['initial'][0],tuple(meta['initial'][1]))
                if spec in duplicate_specs:raise ValueError('Duplicate problem specification')
                duplicate_specs.add(spec);seen.add(pid);keys[split].add(key)
                if r!=json.loads((dataset/'records'/(pid+'.json')).read_text()):raise ValueError('Export/record mismatch')
                descriptors.append(dict(problem_id=pid,n=meta['n'],boxes=meta['boxes'],cost=r['optimal_cost'],fallback=not meta['graph_complete']))
    overlap={a+'/'+b:len(keys[a]&keys[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    if any(overlap.values()):raise ValueError('Layout-equivalence leakage')
    if count>=len(descriptors):selected=descriptors
    else:
        selected=[]
        quotas=[2,2,3,3] if count==10 else [count//4+(i<count%4) for i in range(4)]
        for (n,k),quota in zip([(5,1),(5,2),(6,2),(6,3)],quotas):
            group=sorted([d for d in descriptors if (d['n'],d['boxes'])==(n,k)],key=lambda d:(d['cost'],d['problem_id']))
            choices=[group[int(i)] for i in np.linspace(0,len(group)-1,quota)] if quota else []
            if quota>=3 and any(d['fallback'] for d in group):choices[1]=next(d for d in group if d['fallback'])
            selected.extend(choices)
    atomic_json(out/'manifest.json',dict(dataset=str(dataset),selected=selected,source_hashes=source_hashes,graph_limit=graph_limit,time_limit=time_limit,workers=workers,
        selection='Per configuration: cost extremes/median; include a generation fallback in the three-box pilot'))
    rows=[];stop=threading.Event();peaks=dict(aggregate_rss_mib=0.,aggregate_pss_mib=0.)
    def monitor():
        while not stop.wait(.05):
            measurements=[rss_pss(pid) for pid in [os.getpid(),*[p.pid for p in multiprocessing.active_children() if p.pid]]]
            peaks['aggregate_rss_mib']=max(peaks['aggregate_rss_mib'],sum(x[0] for x in measurements))
            peaks['aggregate_pss_mib']=max(peaks['aggregate_pss_mib'],sum(x[1] for x in measurements))
    thread=threading.Thread(target=monitor,daemon=True);thread.start();failures=[]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(work,(str(dataset/'records'/(d['problem_id']+'.json')),str(out),graph_limit,time_limit)):d for d in selected}
            for future in as_completed(futures):
                descriptor=futures[future]
                try:rows.append(future.result());print(f'Verified {len(rows)}/{len(selected)} {descriptor["problem_id"]}',flush=True)
                except Exception as exc:failures.append(dict(problem_id=descriptor['problem_id'],error=str(exc)));print('FAILED',descriptor['problem_id'],str(exc),flush=True)
    finally:
        stop.set();thread.join();rows.sort(key=lambda r:(r['n'],r['boxes'],r['problem_id']))
        with (out/'results.jsonl').open('w') as stream:
            for r in rows:stream.write(json.dumps(r,sort_keys=True)+'\n')
        report=dict(complete=len(rows)==len(selected),problems=len(rows),requested=len(selected),failures=failures,elapsed_s=time.perf_counter()-started,
            memory=peaks,memory_measurement='50ms parent+worker RSS sum (shared pages counted repeatedly) and proportional PSS sum; Linux MiB',
            workers=workers,source_hashes=source_hashes,source_unchanged=all(hash_file(dataset/(s+'.jsonl'))==h for s,h in source_hashes.items()),
            dataset_problems_validated_for_split=len(descriptors),layout_overlap=overlap,validation=dict(
                reachable_states=sum(r['validation']['reachable_states'] for r in rows),solvable_states=sum(r['validation']['solvable_states'] for r in rows),
                deadlock_states=sum(r['validation']['deadlock_states'] for r in rows),finite_labels=sum(r['validation']['finite_labels'] for r in rows),
                legal_transitions=sum(r['validation']['verified_legal_transitions'] for r in rows),
                previously_unverified_now_proven_unsolvable=sum(r['validation'].get('previously_unverified_now_proven_unsolvable',0) for r in rows)),**aggregate(rows))
        atomic_json(out/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['by_configuration_and_difficulty','by_grid']},indent=2))
    return int(not report['complete'])
