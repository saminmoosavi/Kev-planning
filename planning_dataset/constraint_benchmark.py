"""OFFLINE ONLY: full-state validation and exact-bound comparison for constraints.

Enumeration is confined to this experiment module and oracle.py; constraints.py
never imports either module. No LP is solved here: saved oracle weights are read.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .constraints import blocksworld_layer
from .oracle import state_graph, exact_distances, metrics
from .pipeline import atomic_json

TOLERANCE=1e-7


def evaluate(features, edges, exact, goals, sampled, normalized, bound):
    potential=features @ normalized
    h=np.maximum(0,bound-potential)
    edge_excess=h[edges[:,0]]-h[edges[:,1]]-1
    checks=dict(consistency_violations=int(np.sum(edge_excess>TOLERANCE)),
                admissibility_violations=int(np.sum(h-exact>TOLERANCE)),
                goal_zero_violations=int(np.sum(h[goals]>TOLERANCE)),
                goal_bound_violations=int(bound>potential[goals].min()+TOLERANCE),
                max_consistency_excess=float(np.maximum(edge_excess,0).max(initial=0)),
                max_admissibility_excess=float(np.maximum(h-exact,0).max(initial=0)))
    if any(checks[k] for k in ['consistency_violations','admissibility_violations','goal_zero_violations','goal_bound_violations']):
        raise ValueError(f'Invalid heuristic: {checks}')
    result=metrics(h[sampled],exact[sampled])
    result['mse']=result['squared_error_sum']/result['states']
    result.update(checks)
    result['bound_gap']=float(potential[goals].min()-bound)
    return result,h[sampled]


def aggregate(rows):
    report={}
    for n in sorted({r['blocks'] for r in rows}):
        rr=[r for r in rows if r['blocks']==n]
        modes=defaultdict(list)
        for r in rr:
            for name,measure in r['modes'].items():modes[name].append(measure)
            modes['random_conservative'].extend(r['random'])
        summary={}
        for name,measurements in modes.items():
            states=sum(x['states'] for x in measurements);nong=sum(x['non_goal_states'] for x in measurements)
            summary[name]=dict(evaluations=len(measurements),states=states,non_goal_states=nong,
                mae=sum(x['absolute_error_sum'] for x in measurements)/states,
                mse=sum(x['squared_error_sum'] for x in measurements)/states,
                rmse=(sum(x['squared_error_sum'] for x in measurements)/states)**.5,
                tightness=sum(x['tightness_sum'] for x in measurements)/nong,
                zero_non_goal_frequency=sum(x['zero_non_goal_count'] for x in measurements)/nong,
                mean_goal_bound_gap=float(np.mean([x['bound_gap'] for x in measurements])),
                consistency_violations=sum(x['consistency_violations'] for x in measurements),
                admissibility_violations=sum(x['admissibility_violations'] for x in measurements),
                goal_zero_violations=sum(x['goal_zero_violations'] for x in measurements),
                goal_bound_violations=sum(x['goal_bound_violations'] for x in measurements))
        summary['oracle_normalization']=dict(min_scale=min(r['oracle_scale'] for r in rr),max_scale=max(r['oracle_scale'] for r in rr),
            max_exact_prediction_change=max(r['oracle_max_prediction_change'] for r in rr),
            tightness_loss=summary['oracle_reference']['tightness']-summary['oracle_exact']['tightness'])
        summary['conservative_tightness_loss']=summary['oracle_exact']['tightness']-summary['oracle_conservative']['tightness']
        summary['gradient_checks']=dict(trials=sum(len(r['random']) for r in rr),
            finite=sum(x['gradient_finite'] for r in rr for x in r['random']),
            nonzero=sum(x['gradient_nonzero'] for r in rr for x in r['random']),
            zero=sum(not x['gradient_nonzero'] for r in rr for x in r['random']))
        for complete in [False,True]:
            subset=[r for r in rr if r['complete_goal']==complete]
            count=sum(r['modes']['oracle_exact']['non_goal_states'] for r in subset)
            summary['complete_goals' if complete else 'partial_goals']=dict(problems=len(subset),
                exact_tightness=sum(r['modes']['oracle_exact']['tightness_sum'] for r in subset)/count if count else None,
                conservative_tightness=sum(r['modes']['oracle_conservative']['tightness_sum'] for r in subset)/count if count else None)
        report[str(n)]=summary
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('dataset-1000'))
    parser.add_argument('--oracle',type=Path,default=Path('oracle-results/results.jsonl'))
    parser.add_argument('--out',type=Path,default=Path('constraint-results'))
    parser.add_argument('--random-trials',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--limit-per-size',type=int)
    args=parser.parse_args()
    if args.random_trials<=0 or (args.limit_per_size is not None and args.limit_per_size<=0):parser.error('Counts must be positive')
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(args.seed)
    dataset,out=args.dataset.resolve(),args.out.resolve()
    if out==dataset or dataset in out.parents:parser.error('Output must be outside dataset')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.jsonl').exists():parser.error('Choose a fresh result directory')
    records=[];hashes={}
    for split in ['train','validation','test']:
        data=(dataset/(split+'.jsonl')).read_bytes();hashes[split]=hashlib.sha256(data).hexdigest()
        records.extend(json.loads(line) for line in data.splitlines())
    counts=defaultdict(int);selected=[]
    for r in sorted(records,key=lambda r:(len(r['objects']),r['problem_id'])):
        n=len(r['objects'])
        if args.limit_per_size is None or counts[n]<args.limit_per_size:selected.append(r);counts[n]+=1
    oracle_data=args.oracle.read_bytes();oracle={r['problem_id']:r for r in map(json.loads,oracle_data.splitlines())}
    rows=[];started=time.perf_counter();transitions=graphstates=0
    try:
        with (out/'results.jsonl').open('w') as stream:
            for record in selected:
                pid=record['problem_id'];predicates=record['grounded_predicates']
                states,index,features,edges,reverse,_=state_graph(tuple(record['objects']),tuple(predicates))
                goal=set(record['goal_predicates']);goals=np.asarray([i for i,s in enumerate(states) if goal<=s])
                exact=exact_distances(reverse,goals)
                sampled=np.asarray([index[frozenset(s['predicates'])] for s in record['sampled_states']])
                labels=torch.tensor([s['optimal_cost_to_go'] for s in record['sampled_states']],dtype=torch.float64)
                if not np.array_equal(labels.numpy(),exact[sampled]):raise ValueError('Inexact labels')
                layer=blocksworld_layer(record);box=blocksworld_layer(record,infer_goal_mutex=False)
                # For Blocksworld all effects are fixed under the supplied sound mutexes.
                if not torch.equal(layer.action_effect_matrix,layer.fixed_effect_matrix):raise ValueError('Missing invariant')
                sample_features=torch.tensor(features[sampled],dtype=torch.float64)
                original=torch.tensor([oracle[pid]['weights'][p] for p in predicates],dtype=torch.float64)
                output=layer(original,sample_features,labels)
                w=output.weights.detach().numpy();orig=original.numpy()
                exact_bound=float((features[goals]@w).min()) # OFFLINE comparison only.
                modes={};predictions={}
                for mode,weights,bound in [('oracle_reference',orig,oracle[pid]['goal_potential_lower_bound']),
                    ('oracle_exact',w,exact_bound),('oracle_conservative',w,output.goal_lower_bound.item()),
                    ('oracle_box',w,box.goal_bound(output.weights).item())]:
                    modes[mode],predictions[mode]=evaluate(features,edges,exact,goals,sampled,weights,bound)
                assert np.allclose(predictions['oracle_conservative'],output.heuristic.detach().numpy(),atol=1e-10)
                random=[]
                for trial in range(args.random_trials):
                    magnitude=[.1,1.,10.][trial%3]
                    rw=(torch.randn(len(predicates),generator=generator,dtype=torch.float64)*magnitude).requires_grad_()
                    random_out=layer(rw,sample_features,labels)
                    random_out.mse.backward()
                    finite=rw.grad is not None and bool(torch.isfinite(rw.grad).all())
                    if not finite:raise ValueError('Missing or nonfinite gradient')
                    stats,random_predictions=evaluate(features,edges,exact,goals,sampled,random_out.weights.detach().numpy(),random_out.goal_lower_bound.item())
                    if not np.allclose(random_predictions,random_out.heuristic.detach().numpy(),atol=1e-10):raise ValueError('Prediction mismatch')
                    if abs(stats['mse']-random_out.mse.item())>1e-8:raise ValueError('MSE mismatch')
                    stats.update(scale=random_out.scale.item(),gradient_finite=finite,
                        gradient_nonzero=bool((rw.grad.abs()>1e-12).any()),gradient_norm=rw.grad.norm().item(),weight_std=magnitude)
                    random.append(stats)
                complete=bool(layer.goal_unknown.sum()==0)
                rows.append(dict(problem_id=pid,blocks=len(record['objects']),complete_goal=complete,
                    oracle_scale=output.scale.item(),oracle_max_prediction_change=float(np.abs(predictions['oracle_reference']-predictions['oracle_exact']).max()),
                    conservative_goal_bound=output.goal_lower_bound.item(),exact_goal_bound=exact_bound,modes=modes,random=random))
                stream.write(json.dumps(rows[-1],sort_keys=True)+'\n');stream.flush()
                transitions+=len(edges)*(4+args.random_trials);graphstates+=len(states)*(4+args.random_trials)
                if len(rows)%100==0 or len(rows)==len(selected):print(f'Validated {len(rows)}/{len(selected)} problems',flush=True)
    finally:
        unchanged=all(hashlib.sha256((dataset/(s+'.jsonl')).read_bytes()).hexdigest()==h for s,h in hashes.items())
        summary=dict(complete=len(rows)==len(selected),problems=len(rows),random_trials_per_problem=args.random_trials,
            seed=args.seed,dtype='float64',tolerance=TOLERANCE,torch_version=torch.__version__,elapsed_s=time.perf_counter()-started,
            source_hashes=hashes,oracle_sha256=hashlib.sha256(oracle_data).hexdigest(),source_unchanged=unchanged,
            verified_transition_instances=transitions,verified_state_instances=graphstates,by_size=aggregate(rows))
        atomic_json(out/'summary.json',summary)
    print(json.dumps(summary['by_size'],indent=2))

if __name__=='__main__':main()
