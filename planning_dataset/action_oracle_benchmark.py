"""Resumable action-level oracle benchmark on exact larger Blocksworld labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import re
import time
import numpy as np
import scipy
import torch
from . import blocks
from .constraints import blocksworld_layer
from .model import trajectory
from .pipeline import atomic_json, digest
from .action_oracle import solve_action_lp, features, measurements, median_call_seconds, TOLERANCE


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files(dataset, small_dataset):
    paths = list(dataset.rglob('*'))
    paths += [small_dataset/(split+'.jsonl') for split in ('train','validation','test')]
    paths += list(Path(__file__).parent.glob('*.py'))
    paths += [Path('oracle-results/results.jsonl'),Path('conservative-oracle-results/results.jsonl')]
    return {str(p.resolve()):file_hash(p) for p in paths if p.is_file()}


def validate_exact_record(record, dataset):
    pid = record['problem_id']
    attempt = json.loads((dataset/'attempts'/(pid+'.json')).read_text())
    saved = json.loads((dataset/'records'/(pid+'.json')).read_text())
    plan = json.loads((dataset/'plans'/(pid+'.json')).read_text())
    if record != saved or attempt['status'] != 'solved' or attempt['returncode'] != 0 or 'astar(lmcut())' not in attempt['command']:
        raise ValueError('Unverified optimal record')
    states = trajectory(frozenset(record['initial_state']),plan['actions'],blocks.actions(record['objects']))
    if len(states)-1 != record['optimal_cost'] or not set(record['goal_predicates']) <= states[-1]:
        raise ValueError('Invalid saved optimal plan')
    exact = {s:len(states)-1-i for i,s in enumerate(states)}
    for sample in record['sampled_states']:
        if sample['label_method'] != 'optimal-plan-suffix' or exact[frozenset(sample['predicates'])] != sample['optimal_cost_to_go']:
            raise ValueError('Label is not a verified optimal-plan suffix')
    if record['domain_pddl'] != blocks.DOMAIN:
        raise ValueError('Unsupported benchmark domain')


def current_address_space_peak_mib():
    # VmHWM belongs to the current address space; ru_maxrss can retain the
    # pre-exec fork parent's high-water mark in multiprocessing spawn workers.
    return int(re.search(r'^VmHWM:\s+(\d+)', Path('/proc/self/status').read_text(), re.M)[1])/1024


def worker(record, time_limit, tolerance):
    torch.set_num_threads(1)
    started = time.perf_counter()
    baseline_rss = current_address_space_peak_mib()
    t = time.perf_counter()
    layer = blocksworld_layer(record)
    initialization = time.perf_counter()-t
    x = features(record)
    states = torch.tensor(x,dtype=torch.float64)
    labels = np.asarray([s['optimal_cost_to_go'] for s in record['sampled_states']],dtype=float)
    weights, output, lp = solve_action_lp(layer,x,time_limit,tolerance)
    normalized, bound = output.weights.detach(), output.goal_lower_bound.detach()
    independent_bound = float((normalized*layer.goal_true).sum() + (normalized.clamp_max(0)*layer.goal_unknown).sum())
    direct = torch.relu(bound-states@normalized)
    if not torch.allclose(direct,output.heuristic,atol=tolerance,rtol=0):
        raise ValueError('Actual constraint layer differs from cached inference')
    # Boolean-relaxation minimizer is a certificate for every legal goal completion.
    goal_minimizer = layer.goal_true + layer.goal_unknown*(normalized < 0)
    goal_output = layer(weights,goal_minimizer.unsqueeze(0))
    action_bounds = layer.transition_upper_bounds(normalized)
    action_excess = action_bounds-layer.action_costs
    metric = measurements(output.heuristic.numpy(),labels,tolerance)
    checks = dict(action_consistency_violations=int((action_excess>tolerance).sum()),
        max_action_consistency_excess=float(action_excess.clamp_min(0).max()),
        goal_bound_error=abs(independent_bound-bound.item()),
        relaxed_goal_zero_violations=int((goal_output.heuristic>tolerance).sum()),
        labeled_goal_zero_violations=int(((labels==0)&(output.heuristic.numpy()>tolerance)).sum()),
        goal_zero_guaranteed=True, normalization_scale=output.scale.item(),
        all_grounded_actions_certified=len(layer.action_costs), complete_state_space_enumerated=False)
    # Check all sampled-state applicable transitions, without expanding a graph.
    index = {p:i for i,p in enumerate(record['grounded_predicates'])}
    targets, sources = [], []
    actions = blocks.actions(record['objects'])
    for i,sample in enumerate(record['sampled_states']):
        state = frozenset(sample['predicates'])
        for action in actions:
            if action.pre <= state:
                target = action.apply(state)
                if not blocks.valid(target,record['objects']):
                    raise ValueError('Invalid one-step successor')
                row = np.zeros(len(index))
                row[[index[p] for p in target]] = 1
                targets.append(row); sources.append(i)
    if targets:
        target_h = torch.relu(bound-torch.tensor(np.asarray(targets),dtype=torch.float64)@normalized).numpy()
        edge_excess = output.heuristic.numpy()[sources]-target_h-1
        checks.update(sampled_applicable_transitions=len(targets),sampled_transition_consistency_violations=int(np.sum(edge_excess>tolerance)))
    wgrad = weights.clone().requires_grad_()
    differentiable = layer(wgrad,states,torch.tensor(labels,dtype=torch.float64))
    differentiable.mse.backward()
    checks['differentiable_gradient_finite'] = bool(torch.isfinite(wgrad.grad).all())
    checks['differentiable_gradient_norm'] = wgrad.grad.norm().item()
    if (metric['admissibility_violations'] or checks['action_consistency_violations'] or
        checks['relaxed_goal_zero_violations'] or checks['labeled_goal_zero_violations'] or
        checks.get('sampled_transition_consistency_violations',0) or checks['goal_bound_error']>tolerance or
        not checks['differentiable_gradient_finite']):
        raise ValueError(f'Oracle verification failed: {checks}, {metric}')
    with torch.inference_mode():
        normalization = median_call_seconds(lambda:layer.normalize(weights))
        goal_bound_time = median_call_seconds(lambda:layer.goal_bound(normalized))
        cached_evaluation = median_call_seconds(lambda:torch.relu(bound-states@normalized))
        actual_layer = median_call_seconds(lambda:layer(weights,states))
        single_state = median_call_seconds(lambda:torch.relu(bound-states[0]@normalized))
    row = dict(problem_id=record['problem_id'],blocks=len(record['objects']),predicates=len(index),actions=len(actions),
        sampled_states=len(states),weights=dict(zip(record['grounded_predicates'],weights.tolist())),
        normalized_weights=dict(zip(record['grounded_predicates'],normalized.tolist())),
        goal_bound=bound.item(),average_unclipped_heuristic=output.raw_heuristic.mean().item(),lp=lp,
        metrics=metric,checks=checks,timing=dict(constraint_initialization_seconds=initialization,
        normalization_seconds=normalization,goal_bound_seconds=goal_bound_time,
        cached_evaluation_seconds_per_state=cached_evaluation/len(states),
        full_layer_seconds_per_state=actual_layer/len(states),cached_single_state_seconds=single_state,
        batch_size=len(states),total_problem_seconds=time.perf_counter()-started),
        baseline_worker_rss_mib=baseline_rss,peak_worker_rss_mib=current_address_space_peak_mib(),
        rusage_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        memory_measurement='Linux /proc/self/status VmHWM, current address space, includes imports',
        samples=[dict(predicates=s['predicates'],exact_cost_to_go=float(y),heuristic=float(h),raw_heuristic=float(raw))
                 for s,y,h,raw in zip(record['sampled_states'],labels,output.heuristic.tolist(),output.raw_heuristic.tolist())])
    return row


def summarize(out, selected):
    rows = [json.loads((out/'records'/(r['problem_id']+'.json')).read_text()) for r in selected
            if (out/'records'/(r['problem_id']+'.json')).exists()]
    summary = dict(complete=len(rows)==len(selected),problems=len(rows),requested_problems=len(selected),
                   sampled_states=sum(r['sampled_states'] for r in rows),tolerance=TOLERANCE,by_blocks={})
    for n in sorted({len(r['objects']) for r in selected}):
        group = [r for r in rows if r['blocks']==n]
        if not group:
            continue
        count = sum(r['sampled_states'] for r in group)
        nong = sum(r['metrics']['non_goal_states'] for r in group)
        metrics = dict(problems=len(group),sampled_states=count,non_goal_states=nong,
            grounded_predicates_per_problem=group[0]['predicates'],grounded_actions_per_problem=group[0]['actions'],
            total_grounded_actions=sum(r['actions'] for r in group),
            tightness=sum(r['metrics']['tightness_sum'] for r in group)/nong,
            mae=sum(r['metrics']['absolute_error_sum'] for r in group)/count,
            rmse=(sum(r['metrics']['squared_error_sum'] for r in group)/count)**.5,
            zero_non_goal_frequency=sum(r['metrics']['zero_non_goal_count'] for r in group)/nong,
            admissibility_violations=sum(r['metrics']['admissibility_violations'] for r in group),
            action_consistency_violations=sum(r['checks']['action_consistency_violations'] for r in group),
            goal_zero_violations=sum(r['checks']['labeled_goal_zero_violations']+r['checks']['relaxed_goal_zero_violations'] for r in group),
            goal_zero_guaranteed_problems=sum(r['checks']['goal_zero_guaranteed'] for r in group),
            sampled_transition_consistency_violations=sum(r['checks'].get('sampled_transition_consistency_violations',0) for r in group),
            sampled_applicable_transitions=sum(r['checks'].get('sampled_applicable_transitions',0) for r in group),
            lp_optimization_total_seconds=sum(r['lp']['lp_optimization_seconds'] for r in group),
            lp_optimization_mean_seconds=float(np.mean([r['lp']['lp_optimization_seconds'] for r in group])),
            constraint_initialization_mean_seconds=float(np.mean([r['timing']['constraint_initialization_seconds'] for r in group])),
            normalization_mean_seconds=float(np.mean([r['timing']['normalization_seconds'] for r in group])),
            cached_evaluation_microseconds_per_state=sum(r['timing']['cached_evaluation_seconds_per_state']*r['sampled_states'] for r in group)/count*1e6,
            full_layer_microseconds_per_state=sum(r['timing']['full_layer_seconds_per_state']*r['sampled_states'] for r in group)/count*1e6,
            cached_single_state_mean_microseconds=float(np.mean([r['timing']['cached_single_state_seconds'] for r in group]))*1e6,
            peak_worker_rss_mib=max(r['peak_worker_rss_mib'] for r in group),
            max_normalization_scale=max(r['checks']['normalization_scale'] for r in group))
        summary['by_blocks'][str(n)] = metrics
    atomic_json(out/'summary.json',summary)
    if rows:
        temp = out/'results.jsonl.tmp'
        with temp.open('w') as stream:
            for r in rows:
                stream.write(json.dumps(r,sort_keys=True)+'\n')
        temp.replace(out/'results.jsonl')
        table = [dict(blocks=n,**r) for n,r in summary['by_blocks'].items()]
        with (out/'metrics.csv.tmp').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
        (out/'metrics.csv.tmp').replace(out/'metrics.csv')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('blocksworld-scalability'))
    parser.add_argument('--small-dataset',type=Path,default=Path('dataset-1000'))
    parser.add_argument('--out',type=Path,default=Path('blocksworld-action-oracle'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--lp-time-limit',type=float,default=60.)
    args = parser.parse_args()
    if min(args.workers,args.lp_time_limit)<=0:
        parser.error('Positive worker and LP limits required')
    dataset, small, out = args.dataset.resolve(),args.small_dataset.resolve(),args.out.resolve()
    for source in (dataset,small):
        if out==source or source in out.parents or out in source.parents:
            parser.error('Output and input directory trees must be separate')
    selected = [json.loads(line) for split in ('train','validation','test')
                for line in (dataset/(split+'.jsonl')).read_text().splitlines()]
    selected.sort(key=lambda r:(len(r['objects']),r['problem_id']))
    if len(selected)!=35 or sum(len(r['sampled_states']) for r in selected)!=963 or len({r['problem_id'] for r in selected})!=35:
        parser.error('Expected the existing 35 problems and 963 exact labels')
    for record in selected:
        validate_exact_record(record,dataset)
    out.mkdir(exist_ok=True,parents=True)
    lock = (out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (out/'records').mkdir(exist_ok=True)
    config = dict(dataset=str(dataset),small_dataset=str(small),lp_time_limit=args.lp_time_limit,
                  tolerance=TOLERANCE,objective='maximize mean unclipped inference-compatible potential heuristic',version=1)
    current_hashes = protected_files(dataset,small)
    if (out/'manifest.json').exists():
        manifest = json.loads((out/'manifest.json').read_text())
        if manifest['config']!=config or manifest['protected_hashes']!=current_hashes:
            parser.error('Resume configuration or protected inputs changed')
    else:
        manifest = dict(config=config,problem_ids=[r['problem_id'] for r in selected],protected_hashes=current_hashes,
                        numpy_version=np.__version__,scipy_version=scipy.__version__,torch_version=torch.__version__)
        atomic_json(out/'manifest.json',manifest)
    from .action_oracle_regression import run
    regression = run(small,out/'regression',args.lp_time_limit,TOLERANCE)
    if not regression['passed']:
        raise ValueError('Small-instance regression gate failed')
    pending = [r for r in selected if not (out/'records'/(r['problem_id']+'.json')).exists()]
    print(f'Regression passed; larger problems pending: {len(pending)}',flush=True)
    summarize(out,selected)
    failures = []
    # Spawn fresh workers so per-address-space VmHWM includes only this problem and imports.
    with ProcessPoolExecutor(max_workers=min(args.workers,os.cpu_count() or 1),
                             mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
        futures = {pool.submit(worker,r,args.lp_time_limit,TOLERANCE):r for r in pending}
        for future in as_completed(futures):
            record = futures[future]
            try:
                row = future.result()
                atomic_json(out/'records'/(row['problem_id']+'.json'),row)
                print(json.dumps(dict(problem_id=row['problem_id'],blocks=row['blocks'],tightness=row['metrics']['tightness'],lp_seconds=row['lp']['lp_optimization_seconds'])),flush=True)
            except Exception as exc:
                failures.append(dict(problem_id=record['problem_id'],error=str(exc)))
                print(f"Failed {record['problem_id']}: {exc}",flush=True)
            atomic_json(out/'failures.json',failures)
            summarize(out,selected)
    unchanged = protected_files(dataset,small)==manifest['protected_hashes']
    atomic_json(out/'preservation_report.json',dict(valid=unchanged,protected_files=len(current_hashes)))
    if not unchanged:
        raise ValueError('Protected files changed')
    summary = summarize(out,selected)
    print(json.dumps(summary,indent=2),flush=True)
    return int(not summary['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
