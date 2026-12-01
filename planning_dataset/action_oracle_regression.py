"""Small-only graph regression gate for the action-level potential LP."""
import json
from pathlib import Path
import numpy as np
import torch
from . import blocks
from .constraints import blocksworld_layer
from .action_oracle import solve_action_lp, features, measurements, TOLERANCE
from .pipeline import atomic_json


def select(records):
    selected = []
    for n in (3,4,5,6):
        for complete in (False,True):
            group = sorted([r for r in records if len(r['objects']) == n and
                            blocks.valid(frozenset(r['goal_predicates']),r['objects']) == complete],
                           key=lambda r:(r['optimal_cost'],r['problem_id']))
            if len(group) < 2:
                raise ValueError('Need two complete and partial goals per small size')
            selected.extend([group[0],group[-1]])
    return selected


def compare(record, time_limit=60, tolerance=TOLERANCE):
    if len(record['objects']) > 6:
        raise ValueError('Graph regression is restricted to 3–6 blocks')
    # Graph imports and exhaustive validation are confined to this small-only gate.
    from .oracle import fit_problem, state_graph, exact_distances
    from .conservative_oracle import optimize
    torch.set_num_threads(1)
    layer = blocksworld_layer(record)
    weights, output, lp = solve_action_lp(layer, features(record), time_limit, tolerance)
    _, _, previous_output, previous_lp = optimize(record)
    exact_oracle = fit_problem(record, time_limit, tolerance)
    states, index, phi, edges, reverse, _ = state_graph(tuple(record['objects']),tuple(record['grounded_predicates']))
    goals = np.asarray([i for i,s in enumerate(states) if set(record['goal_predicates']) <= s])
    exact = exact_distances(reverse,goals)
    sampled = np.asarray([index[frozenset(s['predicates'])] for s in record['sampled_states']])
    labels = np.asarray([s['optimal_cost_to_go'] for s in record['sampled_states']])
    if not np.array_equal(labels,exact[sampled]):
        raise ValueError('Small regression labels disagree with exact graph')
    raw = output.goal_lower_bound.item() - phi @ output.weights.numpy()
    h = np.maximum(raw,0)
    checks = dict(graph_states=len(states), graph_transitions=len(edges), goal_states=len(goals),
                  admissibility_violations=int(np.sum(h-exact > tolerance)),
                  consistency_violations=int(np.sum(h[edges[:,0]]-h[edges[:,1]]-1 > tolerance)),
                  raw_consistency_violations=int(np.sum(raw[edges[:,0]]-raw[edges[:,1]]-1 > tolerance)),
                  goal_zero_violations=int(np.sum(h[goals] > tolerance)),
                  conservative_objective_difference=lp['solver_objective']-previous_lp['solver_objective'],
                  exact_oracle_objective_difference=lp['solver_objective']-exact_oracle['solver_objective'])
    if any(checks[k] for k in ('admissibility_violations','consistency_violations','raw_consistency_violations','goal_zero_violations')):
        raise ValueError(f'Graph guarantee regression: {checks}')
    if abs(checks['conservative_objective_difference']) > tolerance or checks['exact_oracle_objective_difference'] > tolerance:
        raise ValueError(f'Oracle objective regression: {checks}')
    complete = blocks.valid(frozenset(record['goal_predicates']),record['objects'])
    if complete and abs(checks['exact_oracle_objective_difference']) > tolerance:
        raise ValueError('Complete-goal action LP and graph LP objectives must agree')
    result = dict(problem_id=record['problem_id'], blocks=len(record['objects']),complete_goal=complete,
                  action_lp=lp, new=measurements(h[sampled],labels),
                  previous_conservative=measurements(previous_output.heuristic.numpy(),labels),
                  existing_exact_goal_oracle=exact_oracle['metrics'], checks=checks,
                  normalized_weights=output.weights.tolist(), predicates=record['grounded_predicates'])
    return result


def run(dataset, out, time_limit=60, tolerance=TOLERANCE):
    out.mkdir(exist_ok=True)
    records = [json.loads(line) for split in ('train','validation','test')
               for line in (dataset/(split+'.jsonl')).read_text().splitlines()]
    selected = select(records)
    rows = []
    for record in selected:
        path = out/(record['problem_id']+'.json')
        if path.exists():
            row = json.loads(path.read_text())
        else:
            row = compare(record,time_limit,tolerance)
            atomic_json(path,row)
        rows.append(row)
        print(f"Small regression {len(rows)}/{len(selected)}: {row['blocks']} blocks, complete={row['complete_goal']}",flush=True)
    summary = dict(passed=True, problems=len(rows), blocks=[3,4,5,6],
                   complete_goals=sum(r['complete_goal'] for r in rows), partial_goals=sum(not r['complete_goal'] for r in rows),
                   max_conservative_objective_difference=max(abs(r['checks']['conservative_objective_difference']) for r in rows),
                   by_blocks={})
    for n in (3,4,5,6):
        group = [r for r in rows if r['blocks']==n]
        summary['by_blocks'][str(n)] = dict(problems=len(group),sampled_states=sum(r['new']['states'] for r in group),
            graph_states=sum(r['checks']['graph_states'] for r in group),
            graph_transitions=sum(r['checks']['graph_transitions'] for r in group))
        for name in ('new','previous_conservative','existing_exact_goal_oracle'):
            nong = sum(r[name]['non_goal_states'] for r in group)
            summary['by_blocks'][str(n)][name+'_tightness'] = sum(r[name]['tightness_sum'] for r in group)/nong
        summary['by_blocks'][str(n)]['violations'] = {k:sum(r['checks'][k] for r in group) for k in
            ('admissibility_violations','consistency_violations','raw_consistency_violations','goal_zero_violations')}
    atomic_json(out/'summary.json',summary)
    return summary
