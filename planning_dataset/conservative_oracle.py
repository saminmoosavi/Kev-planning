"""Offline oracle optimized for the inference layer's conservative goal bound.

Inference remains in constraints.py. This experiment alone uses SciPy and graphs.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
import torch
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csr_matrix,hstack,vstack
from .constraints import blocksworld_layer
from .constraint_benchmark import evaluate
from .oracle import state_graph,exact_distances
from .pipeline import atomic_json


def auxiliary_loss(output,labels):
    """Non-goal raw MSE: bypass clipping, retain normalization and goal bound.

    Do not force raw values to zero at goals: negative raw values there are valid.
    This is an offline training diagnostic, never part of heuristic inference.
    """
    mask=labels>0
    if mask.any():return (output.raw_heuristic[mask]-labels[mask]).square().mean()
    return output.raw_heuristic.sum()*0


def optimize(record):
    if 'sokoban' in record:
        from .sokoban_oracle import optimize_conservative
        return optimize_conservative(record)
    layer=blocksworld_layer(record)
    if layer.uncertain_add_matrix.count_nonzero() or layer.uncertain_delete_matrix.count_nonzero():
        raise ValueError('This oracle requires exact grounded action changes')
    predicates=record['grounded_predicates'];p=len(predicates)
    unknown=np.flatnonzero(layer.goal_unknown.numpy());k=len(unknown)
    features=np.asarray([[float(atom in s['predicates']) for atom in predicates] for s in record['sampled_states']])
    # z_j <= w_j and z_j <= 0 imply sum(z) <= sum(min(w_j,0)).
    # Every z appears positively in maximization, so equality holds at optimum.
    objective=np.r_[features.mean(axis=0)-layer.goal_true.numpy(),-np.ones(k)]
    action=hstack([csr_matrix(layer.action_effect_matrix.numpy()),csr_matrix((len(layer.action_costs),k))],format='csr')
    zrows=np.arange(k)
    linking=csr_matrix((np.r_[-np.ones(k),np.ones(k)],(np.r_[zrows,zrows],np.r_[unknown,p+zrows])),shape=(k,p+k))
    matrix=vstack([action,linking],format='csr');rhs=np.r_[layer.action_costs.numpy(),np.zeros(k)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
        result=linprog(objective,A_ub=matrix,b_ub=rhs,bounds=[(None,None)]*p+[(None,0)]*k,
            method='highs',options={'threads':1,'time_limit':60,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success or result.status!=0:raise RuntimeError(f'Conservative LP failed: {result.message}')
    weights=torch.tensor(result.x[:p],dtype=torch.float64)
    states=torch.tensor(features,dtype=torch.float64)
    out=layer(weights,states)
    if abs(out.raw_heuristic.mean().item()+result.fun)>1e-7:raise ValueError('LP/layer objective mismatch')
    if k and not np.allclose(result.x[p:],np.minimum(result.x[unknown],0),atol=1e-7):raise ValueError('Invalid bound auxiliaries')
    return layer,weights,out,dict(solver_status=int(result.status),solver_objective=float(-result.fun),
        lp_max_residual=float(np.maximum(matrix@result.x-rhs,0).max(initial=0)),unknown_predicates=k)


def summarize(measurements):
    count=sum(m['states'] for m in measurements);non=sum(m['non_goal_states'] for m in measurements)
    if not count:return None
    return dict(problems=len(measurements),states=count,non_goal_states=non,
        tightness=sum(m['tightness_sum'] for m in measurements)/non if non else None,
        mae=sum(m['absolute_error_sum'] for m in measurements)/count,
        mse=sum(m['squared_error_sum'] for m in measurements)/count,
        rmse=(sum(m['squared_error_sum'] for m in measurements)/count)**.5,
        zero_non_goal_frequency=sum(m['zero_non_goal_count'] for m in measurements)/non if non else None,
        zero_non_goal_count=sum(m['zero_non_goal_count'] for m in measurements),
        consistency_violations=sum(m['consistency_violations'] for m in measurements),
        admissibility_violations=sum(m['admissibility_violations'] for m in measurements),
        goal_zero_violations=sum(m['goal_zero_violations'] for m in measurements),
        goal_bound_violations=sum(m['goal_bound_violations'] for m in measurements))


def aggregate(rows):
    result={}
    for n in sorted({r['blocks'] for r in rows}):
        group=[r for r in rows if r['blocks']==n];modes={}
        for subset,rr in [('all',group),('complete',[r for r in group if r['complete_goal']]),('partial',[r for r in group if not r['complete_goal']])]:
            new=summarize([r['optimized'] for r in rr]);old=summarize([r['previous'] for r in rr])
            modes[subset]=dict(optimized=new,previous=old,tightness_improvement=new['tightness']-old['tightness'] if new else None)
        random=[g for r in group for g in r['gradients']]
        modes['gradients']=dict(trials=len(random),primary_nonzero=sum(g['primary_norm']>1e-12 for g in random),
            auxiliary_nonzero=sum(g['auxiliary_norm']>1e-12 for g in random),combined_nonzero=sum(g['combined_norm']>1e-12 for g in random),
            all_finite=all(g['finite'] for g in random),dead_primary=sum(g['primary_norm']<=1e-12 for g in random),
            dead_rescued=sum(g['primary_norm']<=1e-12 and g['combined_norm']>1e-12 for g in random),
            all_dead_have_clipped_non_goals=all(g['all_non_goals_clipped'] for g in random if g['primary_norm']<=1e-12))
        runs=[r['optimization_diagnostic'] for r in group if r['optimization_diagnostic'] is not None]
        modes['auxiliary_optimization']=dict(problems=len(runs))
        for arm in ['primary','combined']:
            mm=[r[arm] for r in runs]
            modes['auxiliary_optimization'][arm]=summarize(mm)
            modes['auxiliary_optimization'][arm+'_escaped']=sum(r[arm]['zero_non_goal_frequency']<1 for r in runs)
        modes['objective_improvement']=float(np.mean([r['lp']['solver_objective']-r['previous_raw_mean'] for r in group]))
        result[str(n)]=modes
    return result


def diagnostic(layer,start,states,labels,steps,alpha,graph):
    features,edges,exact,goals,sampled=graph
    results={}
    for arm in ['primary','combined']:
        w=start.clone().requires_grad_();optimizer=torch.optim.Adam([w],lr=.05)
        for _ in range(steps):
            optimizer.zero_grad();out=layer(w,states,labels)
            loss=out.mse+(alpha*auxiliary_loss(out,labels) if arm=='combined' else 0)
            loss.backward()
            if not torch.isfinite(w.grad).all():raise ValueError('Nonfinite training gradient')
            optimizer.step()
        out=layer(w,states,labels)
        result,_=evaluate(features,edges,exact,goals,sampled,out.weights.detach().numpy(),out.goal_lower_bound.item())
        result.update(auxiliary_loss=auxiliary_loss(out,labels).item(),primary_loss=out.mse.item())
        results[arm]=result
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('dataset-1000'))
    parser.add_argument('--previous',type=Path,default=Path('constraint-results-final/results.jsonl'))
    parser.add_argument('--out',type=Path,default=Path('conservative-oracle-results'))
    parser.add_argument('--exact-oracle',type=Path,default=Path('oracle-results/results.jsonl'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--limit-per-size',type=int)
    parser.add_argument('--diagnostics-per-size',type=int,default=10)
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--aux-weight',type=float,default=.1)
    args=parser.parse_args()
    if min(args.steps,args.diagnostics_per_size)<=0 or args.aux_weight<=0 or (args.limit_per_size is not None and args.limit_per_size<=0):parser.error('Require positive limits/auxiliary weight')
    torch.set_num_threads(1);torch.manual_seed(args.seed);generator=torch.Generator().manual_seed(args.seed)
    dataset,out=args.dataset.resolve(),args.out.resolve()
    if out==dataset or dataset in out.parents:parser.error('Output must be outside dataset')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error('Output directory in use')
    if (out/'results.jsonl').exists():parser.error('Choose a fresh output directory')
    records=[];hashes={}
    for split in ['train','validation','test']:
        data=(dataset/(split+'.jsonl')).read_bytes();hashes[split]=hashlib.sha256(data).hexdigest();records.extend(map(json.loads,data.splitlines()))
    previous_data=args.previous.read_bytes();previous={r['problem_id']:r for r in map(json.loads,previous_data.splitlines())}
    exact_data=args.exact_oracle.read_bytes();oldweights={r['problem_id']:r for r in map(json.loads,exact_data.splitlines())}
    counts=defaultdict(int);rows=[];diagnostic_counts=defaultdict(int);started=time.perf_counter()
    selected=[]
    for r in sorted(records,key=lambda r:(len(r['objects']),r['problem_id'])):
        n=len(r['objects'])
        if args.limit_per_size is None or counts[n]<args.limit_per_size:selected.append(r);counts[n]+=1
    try:
        with (out/'results.jsonl').open('w') as stream:
            for record in selected:
                pid=record['problem_id'];n=len(record['objects']);pred=record['grounded_predicates'];prev=previous[pid]
                states,index,features,edges,reverse,_=state_graph(tuple(record['objects']),tuple(pred))
                goals=np.asarray([i for i,s in enumerate(states) if set(record['goal_predicates'])<=s]);exact=exact_distances(reverse,goals)
                sampled=np.asarray([index[frozenset(s['predicates'])] for s in record['sampled_states']])
                labels=torch.tensor([s['optimal_cost_to_go'] for s in record['sampled_states']],dtype=torch.float64)
                if not np.array_equal(exact[sampled],labels.numpy()):raise ValueError('Inexact labels')
                layer,w,output,lp=optimize(record);sample_features=torch.tensor(features[sampled],dtype=torch.float64)
                measure,predictions=evaluate(features,edges,exact,goals,sampled,output.weights.numpy(),output.goal_lower_bound.item())
                if not np.allclose(predictions,output.heuristic.numpy(),atol=1e-10):raise ValueError('Layer prediction mismatch')
                # Reconstruct earlier weights to compare the raw objective, not clipped metrics.
                gradients=[];training=None
                for magnitude in [.1,1.,10.]:
                    start=torch.randn(len(pred),generator=generator,dtype=torch.float64)*magnitude
                    rw=start.clone().requires_grad_();out_random=layer(rw,sample_features,labels)
                    aux=auxiliary_loss(out_random,labels)
                    gp=torch.autograd.grad(out_random.mse,rw,retain_graph=True)[0]
                    ga=torch.autograd.grad(aux,rw)[0];gc=gp+args.aux_weight*ga
                    finite=all(bool(torch.isfinite(g).all()) for g in [gp,ga,gc])
                    if not finite:raise ValueError('Nonfinite gradient')
                    primary_norm=gp.norm().item()
                    gradients.append(dict(std=magnitude,primary_mse=out_random.mse.item(),auxiliary_mse=aux.item(),
                        primary_norm=primary_norm,auxiliary_norm=ga.norm().item(),combined_norm=gc.norm().item(),finite=finite,
                        all_non_goals_clipped=bool((out_random.heuristic[labels>0]<=1e-7).all()),
                        max_raw_non_goal=out_random.raw_heuristic[labels>0].detach().max().item()))
                    if primary_norm<=1e-12 and training is None and diagnostic_counts[n]<args.diagnostics_per_size:
                        training=diagnostic(layer,start,sample_features,labels,args.steps,args.aux_weight,(features,edges,exact,goals,sampled))
                        diagnostic_counts[n]+=1
                old=prev['modes']['oracle_conservative']
                # Earlier conservative raw mean can be reconstructed from saved exact weights/bound.
                # Load lazily once: avoids conflating clipped mean with the optimization objective.
                ow=torch.tensor([oldweights[pid]['weights'][p] for p in pred],dtype=torch.float64)
                previous_raw=layer(ow,sample_features).raw_heuristic.mean().item()
                if lp['solver_objective']<previous_raw-1e-7:raise ValueError('New optimum worse than feasible previous raw objective')
                row=dict(problem_id=pid,blocks=n,complete_goal=prev['complete_goal'],weights=dict(zip(pred,map(float,output.weights.tolist()))),
                    goal_bound=output.goal_lower_bound.item(),normalization_scale=output.scale.item(),lp=lp,
                    optimized=measure,previous=old,previous_raw_mean=previous_raw,gradients=gradients,optimization_diagnostic=training)
                rows.append(row);stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush()
                if len(rows)%100==0 or len(rows)==len(selected):print(f'Optimized/verified {len(rows)}/{len(selected)}',flush=True)
    finally:
        unchanged=all(hashlib.sha256((dataset/(s+'.jsonl')).read_bytes()).hexdigest()==h for s,h in hashes.items())
        summary=dict(complete=len(rows)==len(selected),problems=len(rows),elapsed_s=time.perf_counter()-started,seed=args.seed,
            aux_weight=args.aux_weight,diagnostic_steps=args.steps,diagnostics_per_size=args.diagnostics_per_size,
            source_hashes=hashes,previous_sha256=hashlib.sha256(previous_data).hexdigest(),exact_oracle_sha256=hashlib.sha256(exact_data).hexdigest(),source_unchanged=unchanged,
            objective='maximize goal_true@w + sum_unknown min(w,0) - mean_sample(phi)@w subject to D@w<=1',
            auxiliary='MSE(raw_heuristic,h*) on sampled non-goal states; diagnostic combined loss=clipped_MSE+alpha*auxiliary',
            by_size=aggregate(rows))
        atomic_json(out/'summary.json',summary)
    print(json.dumps(summary['by_size'],indent=2))

if __name__=='__main__':main()
