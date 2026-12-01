"""Offline, per-problem signed potential LP benchmark. Never used by KEV inference."""
from __future__ import annotations
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import warnings
import numpy as np
import scipy
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix, hstack, vstack
from . import blocks
from .pipeline import atomic_json

TOLERANCE = 1e-7

@lru_cache(maxsize=4)
def state_graph(objects, predicates):
    """Complete reachable STRIPS graph, cached per size and feature ordering.

    Deduplicate identical transition feature deltas for the LP only. All actual
    edges remain present for independent post-solve consistency verification.
    """
    objects, predicates = tuple(objects), tuple(predicates)
    initial = frozenset({'handempty'} | {f'{p} {x}' for x in objects for p in ('ontable', 'clear')})
    actions = blocks.actions(objects)
    states, index, queue = [initial], {initial: 0}, deque([initial])
    edges, reverse = [], [[]]
    while queue:
        state = queue.popleft()
        source = index[state]
        for action in actions:
            if action.pre <= state:
                target = action.apply(state)
                if target not in index:
                    index[target] = len(states)
                    states.append(target)
                    reverse.append([])
                    queue.append(target)
                destination = index[target]
                edges.append((source, destination))
                reverse[destination].append(source)
    feature_index = {p: i for i, p in enumerate(predicates)}
    if set().union(*states) != set(predicates):
        raise ValueError('Grounded predicate universe differs from complete graph')
    features = np.zeros((len(states), len(predicates)), dtype=np.int8)
    for i, state in enumerate(states):
        if not blocks.valid(state, objects): raise ValueError('Invalid graph state')
        for p in state: features[i, feature_index[p]] = 1
    edges = np.asarray(edges, dtype=np.int64)
    deltas = np.unique(features[edges[:, 1]] - features[edges[:, 0]], axis=0)
    return states, index, features, edges, reverse, csr_matrix(deltas, dtype=float)


def exact_distances(reverse, goal_indices):
    distances = np.full(len(reverse), -1, dtype=np.int64)
    distances[goal_indices] = 0
    queue = deque(int(i) for i in goal_indices)
    while queue:
        target = queue.popleft()
        for source in reverse[target]:
            if distances[source] < 0:
                distances[source] = distances[target] + 1
                queue.append(source)
    if np.any(distances < 0): raise ValueError('Unsolvable state in Blocksworld graph')
    return distances


def metrics(predictions, labels, tolerance=TOLERANCE):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    non_goal = labels > 0
    error = predictions - labels
    positive = np.maximum(error, 0)
    return dict(states=len(labels), non_goal_states=int(non_goal.sum()),
                absolute_error_sum=float(np.abs(error).sum()), squared_error_sum=float(np.square(error).sum()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                tightness_sum=float((predictions[non_goal] / labels[non_goal]).sum()),
                tightness=float((predictions[non_goal] / labels[non_goal]).mean()) if non_goal.any() else None,
                zero_non_goal_count=int(np.sum(non_goal & (predictions <= tolerance))),
                zero_non_goal_frequency=float(np.mean(predictions[non_goal] <= tolerance)) if non_goal.any() else None,
                admissibility_violations=int(np.sum(error > tolerance)),
                max_admissibility_excess=float(positive.max(initial=0)))


def fit_problem(record, time_limit=60.0, tolerance=TOLERANCE):
    """Maximize L - mean(phi(s)) @ w subject to signed-potential constraints.

    P(s)=phi(s)@w, L<=min_goal P(g), h=max(0,L-P(s)). Transition
    constraints are P(t)-P(s)<=1. Goal constraints use every satisfying state,
    rather than the generally insufficient set of explicitly listed goal atoms.
    """
    if 'sokoban' in record:
        from .sokoban_oracle import fit_problem as fit_sokoban
        return fit_sokoban(record,time_limit=time_limit,tolerance=tolerance)
    started = time.perf_counter()
    predicates = tuple(record['grounded_predicates'])
    objects = tuple(record['objects'])
    states, index, features, edges, reverse, deltas = state_graph(objects, predicates)
    goal = frozenset(record['goal_predicates'])
    goals = np.asarray([i for i, s in enumerate(states) if goal <= s], dtype=int)
    if not len(goals): raise ValueError('No goal-satisfying states')
    sampled = np.asarray([index[frozenset(s['predicates'])] for s in record['sampled_states']], dtype=int)
    if not len(sampled): raise ValueError('No sampled states')
    labels = np.asarray([s['optimal_cost_to_go'] for s in record['sampled_states']], dtype=float)
    exact = exact_distances(reverse, goals)
    if not np.array_equal(labels, exact[sampled]): raise ValueError('Dataset label is not exact')
    if exact[index[frozenset(record['initial_state'])]] != record['optimal_cost']:
        raise ValueError('Initial optimal cost is not exact')
    transition_matrix = hstack([deltas, csr_matrix((deltas.shape[0], 1))], format='csr')
    goal_matrix = hstack([csr_matrix(-features[goals], dtype=float), csr_matrix(np.ones((len(goals), 1)))], format='csr')
    matrix = vstack([transition_matrix, goal_matrix], format='csr')
    rhs = np.r_[np.ones(deltas.shape[0]), np.zeros(len(goals))]
    objective = np.r_[features[sampled].mean(axis=0), -1.0]
    # HiGHS receives threads=1 through SciPy; prevent nested CPU oversubscription.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads', category=OptimizeWarning)
        result = linprog(objective, A_ub=matrix, b_ub=rhs,
                         bounds=[(None, None)] * (len(predicates) + 1), method='highs',
                         options=dict(time_limit=time_limit, primal_feasibility_tolerance=1e-9,
                                      dual_feasibility_tolerance=1e-9, threads=1))
    if not result.success or result.status != 0:
        raise RuntimeError(f'LP not optimal: status={result.status}, {result.message}')
    weights, lower = result.x[:-1], float(result.x[-1])
    raw = lower - features @ weights
    heuristic = np.maximum(0, raw)
    constraint_excess = float(np.maximum(matrix @ result.x - rhs, 0).max(initial=0))
    raw_excess = raw[edges[:, 0]] - raw[edges[:, 1]] - 1
    clipped_excess = heuristic[edges[:, 0]] - heuristic[edges[:, 1]] - 1
    checks = dict(legal_transitions=len(edges), unique_transition_constraints=deltas.shape[0],
                  graph_states=len(states), goal_states=len(goals),
                  max_lp_constraint_excess=constraint_excess,
                  raw_consistency_violations=int(np.sum(raw_excess > tolerance)),
                  consistency_violations=int(np.sum(clipped_excess > tolerance)),
                  max_consistency_excess=float(np.maximum(clipped_excess, 0).max(initial=0)),
                  graph_admissibility_violations=int(np.sum(heuristic - exact > tolerance)),
                  max_graph_admissibility_excess=float(np.maximum(heuristic - exact, 0).max(initial=0)),
                  goal_zero_violations=int(np.sum(heuristic[goals] > tolerance)),
                  max_goal_heuristic=float(heuristic[goals].max(initial=0)))
    if constraint_excess > tolerance or any(checks[k] for k in ('raw_consistency_violations', 'consistency_violations', 'graph_admissibility_violations', 'goal_zero_violations')):
        raise ValueError(f'Oracle failed full graph verification: {checks}')
    return dict(problem_id=record['problem_id'], blocks=len(objects),
                weights=dict(zip(predicates, map(float, weights))), goal_potential_lower_bound=lower,
                average_unclipped_heuristic=float(raw[sampled].mean()),
                solver_objective=float(-result.fun), solver_status=int(result.status),
                solver_iterations=int(result.nit), elapsed_s=time.perf_counter()-started,
                metrics=metrics(heuristic[sampled], labels, tolerance), checks=checks,
                samples=[dict(predicates=s['predicates'], exact_cost_to_go=float(label),
                              unclipped_heuristic=float(raw[i]), heuristic=float(heuristic[i]))
                         for s, i, label in zip(record['sampled_states'], sampled, labels)])


def aggregate(rows):
    grouped = {}
    for n in sorted({r['blocks'] for r in rows}):
        rr = [r for r in rows if r['blocks'] == n]
        count = sum(r['metrics']['states'] for r in rr)
        non_goal = sum(r['metrics']['non_goal_states'] for r in rr)
        zeros = sum(r['metrics']['zero_non_goal_count'] for r in rr)
        grouped[str(n)] = dict(problems=len(rr), sampled_states=count, non_goal_states=non_goal,
            mae=sum(r['metrics']['absolute_error_sum'] for r in rr)/count,
            rmse=(sum(r['metrics']['squared_error_sum'] for r in rr)/count)**.5,
            tightness=sum(r['metrics']['tightness_sum'] for r in rr)/non_goal if non_goal else None,
            zero_non_goal_count=zeros, zero_non_goal_frequency=zeros/non_goal if non_goal else None,
            mean_unclipped_heuristic=sum(r['average_unclipped_heuristic']*r['metrics']['states'] for r in rr)/count,
            consistency_violations=sum(r['checks']['consistency_violations'] for r in rr),
            admissibility_violations=sum(r['metrics']['admissibility_violations'] for r in rr),
            full_graph_admissibility_violations=sum(r['checks']['graph_admissibility_violations'] for r in rr),
            goal_zero_violations=sum(r['checks']['goal_zero_violations'] for r in rr),
            verified_transitions=sum(r['checks']['legal_transitions'] for r in rr),
            verified_graph_states=sum(r['checks']['graph_states'] for r in rr),
            macro_problem_mae=float(np.mean([r['metrics']['mae'] for r in rr])),
            macro_problem_tightness=float(np.mean([r['metrics']['tightness'] for r in rr if r['metrics']['tightness'] is not None])))
    return grouped


def _fit(args):
    return fit_problem(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=['blocks','sokoban'], default='blocks')
    parser.add_argument('--sokoban-count', type=int, default=10, help='Representative pilot; use 1000 for full Sokoban run')
    parser.add_argument('--graph-limit', type=int, default=250000)
    parser.add_argument('--dataset', type=Path, default=Path('dataset-1000'))
    parser.add_argument('--out', type=Path, default=Path('oracle-results'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--blocks', nargs='+', type=int, choices=(3,4,5,6), default=[3,4,5,6])
    parser.add_argument('--limit-per-size', type=int)
    parser.add_argument('--lp-time-limit', type=float, default=60)
    args = parser.parse_args()
    if args.domain == 'sokoban':
        from .sokoban_oracle import run_experiment
        return run_experiment(args.dataset,args.out,args.sokoban_count,args.workers,args.graph_limit,args.lp_time_limit)
    if args.workers <= 0 or args.lp_time_limit <= 0 or (args.limit_per_size is not None and args.limit_per_size <= 0):
        parser.error('Limits and workers must be positive')
    dataset, out = args.dataset.resolve(), args.out.resolve()
    if out == dataset or dataset in out.parents: parser.error('Oracle output must be outside the source dataset')
    out.mkdir(parents=True, exist_ok=True)
    # Independent results directory; no source record or label is changed.
    import fcntl
    lock = (out/'.lock').open('w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: parser.error('Output directory in use')
    if (out/'results.jsonl').exists(): parser.error('Results already exist; choose a fresh output directory')
    source_hashes = {}
    records = []
    for split in ('train', 'validation', 'test'):
        path = dataset/(split+'.jsonl')
        data = path.read_bytes()
        source_hashes[split] = hashlib.sha256(data).hexdigest()
        for line in data.splitlines():
            record = json.loads(line)
            if record['domain_pddl'] != blocks.DOMAIN: raise ValueError('Unsupported domain definition')
            if len(record['objects']) in args.blocks: records.append(record)
    if len({r['problem_id'] for r in records}) != len(records): raise ValueError('Duplicate input problems')
    selected = []
    for n in sorted(set(args.blocks)):
        rr = sorted((r for r in records if len(r['objects']) == n), key=lambda r:r['problem_id'])
        selected.extend(rr[:args.limit_per_size] if args.limit_per_size else rr)
    if not selected: parser.error('No matching problems')
    started = time.perf_counter()
    results = []
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool, (out/'results.jsonl').open('w') as stream:
            for row in pool.map(_fit, ((r,args.lp_time_limit,TOLERANCE) for r in selected)):
                results.append(row)
                stream.write(json.dumps(row, sort_keys=True)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
                if len(results)%50 == 0 or len(results)==len(selected):
                    print(f'Verified {len(results)}/{len(selected)} LPs',flush=True)
    finally:
        summary = dict(complete=len(results)==len(selected), problems=len(results), requested_problems=len(selected),
            elapsed_s=time.perf_counter()-started, numpy_version=np.__version__, scipy_version=scipy.__version__,
            tolerance=TOLERANCE, source_jsonl_sha256=source_hashes,
            formulation='P=phi@w; L<=P(g) for every goal state; h=max(0,L-P); maximize mean(L-P(sample))',
            tightness_definition='Mean h(s)/h*(s) over sampled non-goal states; sample-weighted within each size',
            by_size=aggregate(results))
        atomic_json(out/'summary.json',summary)
    print(json.dumps(summary['by_size'],indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
