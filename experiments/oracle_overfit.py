#!/usr/bin/env python3
"""Offline oracle for the deterministic ten-problem overfit evaluation.

No checkpoint loading or neural inference. The existing action LP is reused
through a bounded matrix view. An additional MILP certifies the clipped
objective, which is not a continuous linear-programming objective in general.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
import torch
from planning_dataset import blocks
from planning_dataset.constraints import blocksworld_layer
from planning_dataset.action_oracle import solve_action_lp, measurements, TOLERANCE
from planning_dataset.oracle import state_graph, exact_distances
from planning_dataset.potential_training import load_split, balanced_subset, features, potential_loss, LEVELS
from train_potential import mean_stats


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',',':')).encode()


class BoundedLPView:
    """Give the existing LP compiler extra rows +/-w<=limit, not new actions.

    Heuristic/normalization calls still delegate to the ORIGINAL compiled layer.
    Synthetic rows are only box inequalities in the offline LP representation.
    """
    def __init__(self, layer, limit):
        self.layer=layer
        self.predicates=layer.predicates
        self.goal_true=layer.goal_true
        self.goal_unknown=layer.goal_unknown
        p=len(self.predicates)
        identity=torch.eye(p,dtype=layer.goal_true.dtype)
        self.fixed_effect_matrix=torch.cat([layer.fixed_effect_matrix,identity,-identity])
        extra=torch.zeros((2*p,p),dtype=layer.goal_true.dtype)
        self.uncertain_add_matrix=torch.cat([layer.uncertain_add_matrix,extra])
        self.uncertain_delete_matrix=torch.cat([layer.uncertain_delete_matrix,extra])
        self.action_costs=torch.cat([layer.action_costs,torch.full((2*p,),limit,dtype=layer.goal_true.dtype)])

    def __call__(self, weights, states):
        return self.layer(weights,states)

    def transition_upper_bounds(self, weights):
        return torch.cat([self.layer.transition_upper_bounds(weights),weights,-weights])


def solve_raw_lp(layer, x, limit, time_limit):
    weights,output,info=solve_action_lp(BoundedLPView(layer,limit),x,time_limit=time_limit)
    info.update(real_grounded_actions=len(layer.action_costs),box_inequalities=2*len(layer.predicates),
                objective='mean raw heuristic over sampled non-goals',weight_limit=limit)
    return weights,info


def solve_clipped(layer, x, limit, time_limit):
    """Exact ReLU optimization with binary activation indicators, same potentials.

    Goal auxiliaries z<=w,z<=0 may underestimate min(w,0); monotonicity in
    the goal bound makes their maximum objective equivalent to the true bound.
    Every returned candidate is replayed through the unchanged layer.
    """
    if layer.uncertain_add_matrix.count_nonzero() or layer.uncertain_delete_matrix.count_nonzero():
        raise ValueError('This clipped certifier supports exact Blocksworld action changes only')
    started=time.perf_counter()
    p=len(layer.predicates)
    unknown=np.flatnonzero(layer.goal_unknown.numpy())
    k=len(unknown)
    n=len(x)
    size=p+k+2*n
    d=csr_matrix(layer.fixed_effect_matrix.numpy())
    action=hstack([d,csr_matrix((d.shape[0],k+2*n))],format='csr')
    linking=csr_matrix((np.r_[-np.ones(k),np.ones(k)],
        (np.r_[np.arange(k),np.arange(k)],np.r_[unknown,p+np.arange(k)])),shape=(k,size))
    a=layer.goal_true.numpy()[None,:]-x
    raw=hstack([csr_matrix(a),csr_matrix(np.ones((n,k)))],format='csr')
    low=-limit*(np.abs(a).sum(axis=1)+k)
    high=limit*np.abs(a).sum(axis=1)
    ident=eye(n,format='csr')
    zero=csr_matrix((n,n))
    # raw<=h; h<=raw-low*(1-b); h<=high*b, with h>=0.
    relu1=hstack([raw,-ident,zero],format='csr')
    relu2=hstack([-raw,ident,csr_matrix(np.diag(-low))],format='csr')
    relu3=hstack([csr_matrix((n,p+k)),ident,csr_matrix(np.diag(-high))],format='csr')
    matrix=vstack([action,linking,relu1,relu2,relu3],format='csc')
    rhs=np.r_[layer.action_costs.numpy(),np.zeros(k+n),-low,np.zeros(n)]
    lower=np.r_[np.full(p,-limit),np.full(k,-limit),np.zeros(2*n)]
    upper=np.r_[np.full(p,limit),np.zeros(k),high,np.ones(n)]
    objective=np.r_[np.zeros(p+k),np.full(n,-1/n),np.zeros(n)]
    integrality=np.r_[np.zeros(p+k+n),np.ones(n)]
    build=time.perf_counter()-started
    started=time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        result=milp(objective,integrality=integrality,bounds=Bounds(lower,upper),
            constraints=LinearConstraint(matrix,-np.inf,rhs),
            options=dict(time_limit=time_limit,mip_rel_gap=1e-9,threads=1,
                         primal_feasibility_tolerance=1e-9,mip_feasibility_tolerance=1e-9))
    seconds=time.perf_counter()-started
    info=dict(solver_status=int(result.status),solver_message=result.message,
        optimal=bool(result.success and result.status==0),milp_build_seconds=build,
        milp_optimization_seconds=seconds,objective='mean clipped heuristic over sampled non-goals',
        binary_variables=n,weight_limit=limit)
    if result.x is None:
        raise RuntimeError(f'No clipped-oracle solution: {info}')
    w=torch.tensor(result.x[:p],dtype=torch.float64)
    out=layer(w,torch.tensor(x,dtype=torch.float64))
    realized=float(out.heuristic.mean())
    gap=abs(realized+result.fun)
    info.update(solver_objective=float(-result.fun),replayed_objective=realized,
        objective_layer_error=gap,mip_gap=float(result.mip_gap),mip_nodes=int(result.mip_node_count),
        objective_upper_bound=float(-result.mip_dual_bound),
        max_lp_residual=float(np.maximum(matrix@result.x-rhs,0).max(initial=0)))
    if info['optimal'] and gap>1e-6:
        raise ValueError(f'Clipped solver/layer disagreement: {info}')
    if out.scale.item()>1+TOLERANCE or info['max_lp_residual']>1e-6:
        raise ValueError(f'Infeasible clipped solution: {info}')
    return w,info


def evaluate_weights(problem,layer,weights,alpha):
    x=features(problem.states,problem.predicates)
    output=layer(weights,x)
    loss,primary,auxiliary=potential_loss(output,problem.labels,alpha)
    base=measurements(output.heuristic.numpy(),problem.labels.numpy())
    sources=[]
    targets=[]
    for i,state in enumerate(problem.states):
        for action in blocks.actions(problem.record['objects']):
            if action.pre<=state:
                sources.append(i)
                targets.append(action.apply(state))
    successor=layer(weights,features(targets,problem.predicates)).heuristic if targets else torch.empty(0)
    consistency=int((output.heuristic[sources]>1+successor+TOLERANCE).sum()) if targets else 0
    stats={key:base[key] for key in ('mae','rmse','tightness','zero_non_goal_frequency','admissibility_violations')}
    stats.update(primary_loss=float(primary),auxiliary_loss=float(auxiliary),total_loss=float(loss),
        consistency_violations=consistency,consistency_edges=len(targets),
        goal_state_violations=int((output.heuristic[problem.labels==0]>TOLERANCE).sum()))
    return output,stats,dict(evaluated_states=len(problem.states),non_goal_states=int((problem.labels>0).sum()),
        goal_states=int((problem.labels==0).sum()),zero_non_goal_count=base['zero_non_goal_count'])


def preflight(config,ids_path):
    if config.get('experiment')!='overfit' or config.get('train_problems')!=10:
        raise ValueError('Require the ten-problem overfit configuration')
    if config['train'].get('evaluation_split','train')!='train':
        raise ValueError('Overfit evaluation is not configured for its training subset')
    selected=balanced_subset(load_split(config['data'],'train'),10)
    ids=[p.record['problem_id'] for p in selected]
    candidates=[Path(config['output'])/'training_problem_ids.json',Path('potential-runs/overfit-fast/training_problem_ids.json')]
    if ids_path is not None:
        candidates=[Path(ids_path)]
        if not candidates[0].exists():
            raise FileNotFoundError(candidates[0])
    available=[path for path in candidates if path.exists()]
    for path in available:
        if json.loads(path.read_text())!=ids:
            raise ValueError(f'Problem selection differs from {path}')
    verification=[]
    for problem in selected:
        layer=blocksworld_layer(problem.record)
        if tuple(layer.predicates)!=problem.predicates:
            raise ValueError('Predicate ordering mismatch')
        if layer.uncertain_add_matrix.count_nonzero() or layer.uncertain_delete_matrix.count_nonzero():
            raise ValueError('Expected exact Blocksworld effects')
        if not torch.equal(layer.fixed_effect_matrix,layer.action_effect_matrix) or not (layer.action_costs==1).all():
            raise ValueError('Action representation/cost mismatch')
        states,index,x,edges,reverse,_=state_graph(tuple(problem.record['objects']),problem.predicates)
        goals=np.array([i for i,s in enumerate(states) if set(problem.record['goal_predicates'])<=s],dtype=int)
        distances=exact_distances(reverse,goals)
        sampled=np.array([index[s] for s in problem.states])
        if not np.array_equal(distances[sampled],problem.labels.numpy()):
            raise ValueError('Dataset costs differ from independent exact distances')
        if not np.array_equal(x[sampled],features(problem.states,problem.predicates).numpy()):
            raise ValueError('Sample feature ordering mismatch')
        verification.append(dict(problem_id=problem.record['problem_id'],blocks=len(problem.record['objects']),
            evaluated_states=len(problem.states),non_goal_states=int((problem.labels>0).sum()),
            sampled_states_sha256=digest(canonical(problem.record['sampled_states'])),
            grounded_predicates_sha256=digest(canonical(problem.predicates)),
            complete_reachable_states=len(states),complete_consistency_edges=len(edges),
            actions=len(layer.action_costs),unknown_goal_predicates=int(layer.goal_unknown.sum())))
    return selected,dict(problem_ids=ids,selection_method='unchanged balanced_subset(load_split(train),10)',
        server_problem_ids_verified=bool(available),verified_id_files=[str(p) for p in available],
        selection_caveat=None if available else 'Server run ID file unavailable; exact subset reconstructed from unchanged deterministic training code and release.',
        exact_labels_verified_by_offline_graph=True,predicate_order_verified=True,
        action_costs_verified=True,constraints_source='unchanged blocksworld_layer(record)',problems=verification)


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config_path,out_path,ids_path=None,time_limit=120):
    text=Path(config_path).read_text()
    try:
        config=json.loads(text)
    except json.JSONDecodeError:
        import yaml
        config=yaml.safe_load(text)
    torch.set_num_threads(1)
    preflight_started=time.perf_counter()
    selected,checked=preflight(config,ids_path)
    preflight_seconds=time.perf_counter()-preflight_started
    out=Path(out_path)
    if (out/'summary.json').exists():
        raise FileExistsError('Output already contains a summary; choose a fresh --out directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'oracle_weights').mkdir(exist_ok=True)
    source_files=[Path(config['data'])/'small/train.jsonl',Path(config['data'])/'release_manifest.json',
        Path(config_path),Path('planning_dataset/constraints.py'),Path('planning_dataset/potential_training.py'),
        Path('planning_dataset/action_oracle.py'),Path('train_potential.py'),Path(__file__)]
    hashes={str(p):digest(p.read_bytes()) for p in source_files}
    (out/'preflight.json').write_text(json.dumps(checked,indent=2))
    (out/'training_problem_ids.json').write_text(json.dumps(checked['problem_ids'],indent=2))
    print(json.dumps(dict(phase='preflight',problems=len(selected),states=sum(len(p.states) for p in selected),
        server_problem_ids_verified=checked['server_problem_ids_verified'],exact_labels_verified=True)),flush=True)
    limit=max(abs(v) for v in LEVELS)-1e-8
    rows=[]
    predictions=[]
    metric_rows={'oracle':[],'lp_raw':[],'clipped_oracle':[]}
    started=time.perf_counter()
    for problem in selected:
        layer=blocksworld_layer(problem.record)
        x=features(problem.states,problem.predicates).numpy()
        non=problem.labels.numpy()>0
        if not non.any():
            raise ValueError('Selected problem has no non-goals')
        lpw,lp=solve_raw_lp(layer,x[non],limit,time_limit)
        clipw,clip=solve_clipped(layer,x[non],limit,time_limit)
        lpout,lpstats,counts=evaluate_weights(problem,layer,lpw,config['train']['auxiliary_loss_weight'])
        clipout,clipstats,_=evaluate_weights(problem,layer,clipw,config['train']['auxiliary_loss_weight'])
        lp_certified=clip['optimal'] and abs(float(lpout.heuristic[non].mean())-clip['objective_upper_bound'])<=1e-6
        oracle_w=lpw if lp_certified else clipw
        output,stats=(lpout,lpstats) if lp_certified else (clipout,clipstats)
        oracle_solution='LP' if lp_certified else 'MILP'
        if clipout.heuristic[non].mean()+1e-6<lpout.heuristic[non].mean():
            raise ValueError('Clipped candidate worse than feasible LP candidate; inspect solver status')
        for key in ('admissibility_violations','consistency_violations','goal_state_violations'):
            if stats[key] or lpstats[key]:
                raise ValueError(f'Empirical constraint violation: {problem.record["problem_id"]} {key}')
        if not (clipw.abs()<=limit+TOLERANCE).all():
            raise ValueError('Oracle weight outside score range')
        # Independent full-state validation is additional, not the logged overfit metric scope.
        states,index,all_x,edges,reverse,_=state_graph(tuple(problem.record['objects']),problem.predicates)
        goals=np.array([i for i,s in enumerate(states) if set(problem.record['goal_predicates'])<=s],dtype=int)
        distances=exact_distances(reverse,goals)
        all_h=layer(oracle_w,torch.tensor(all_x,dtype=torch.float64)).heuristic.numpy()
        full=dict(admissibility_violations=int((all_h-distances>TOLERANCE).sum()),
            consistency_violations=int((all_h[edges[:,0]]>1+all_h[edges[:,1]]+TOLERANCE).sum()),
            goal_state_violations=int((all_h[goals]>TOLERANCE).sum()))
        if any(full.values()):
            raise ValueError(f'Full graph verification failed: {full}')
        pid=problem.record['problem_id']
        lp['clipped_objective_certified']=lp_certified
        metric_rows['lp_raw'].append(lpstats)
        metric_rows['clipped_oracle'].append(clipstats)
        metric_rows['oracle'].append(stats)
        row=dict(problem_id=pid,blocks=len(problem.record['objects']),oracle_solution=oracle_solution,**counts,**stats,
            lp_solver_status=lp['solver_status'],lp_optimization_seconds=lp['lp_optimization_seconds'],
            lp_raw_objective=lp['solver_objective'],lp_replayed_clipped_non_goal_mean=float(lpout.heuristic[non].mean()),
            **{'lp_'+key:value for key,value in lpstats.items()},
            lp_clipped_objective_certified=lp_certified,
            clipped_solver_status=clip['solver_status'],clipped_optimal=clip['optimal'],
            clipped_optimization_seconds=clip['milp_optimization_seconds'],
            clipped_objective=float(clipout.heuristic[non].mean()),clipped_objective_upper_bound=clip['objective_upper_bound'],
            clipped_mip_gap=clip['mip_gap'],full_graph_admissibility_violations=full['admissibility_violations'],
            full_graph_consistency_violations=full['consistency_violations'],full_graph_goal_state_violations=full['goal_state_violations'])
        rows.append(row)
        for i,(state,y,h,raw,lh) in enumerate(zip(problem.states,problem.labels.tolist(),output.heuristic.tolist(),output.raw_heuristic.tolist(),lpout.heuristic.tolist())):
            predictions.append(dict(problem_id=pid,state_index=i,predicates=json.dumps(sorted(state)),h_star=y,
                h_raw=raw,heuristic=h,lp_heuristic=lh,clipped_certificate_heuristic=float(clipout.heuristic[i]),lp_h_raw=float(lpout.raw_heuristic[i]),absolute_error=abs(h-y),squared_error=(h-y)**2,
                tightness=h/y if y else None,is_goal=y==0))
        weight_record=dict(problem_id=pid,predicates=list(problem.predicates),
            oracle_solution=oracle_solution,oracle_weights=oracle_w.tolist(),
            raw_lp_weights=lpw.tolist(),clipped_certificate_weights=clipw.tolist(),
            normalized_oracle_weights=output.weights.tolist(),normalization_scale=float(output.scale),
            goal_bound=float(output.goal_lower_bound),lp=lp,clipped=clip,full_graph_checks=full)
        (out/'oracle_weights'/f'{pid}.json').write_text(json.dumps(weight_record,indent=2))
        write_csv(out/'per_problem_metrics.csv',rows)
        write_csv(out/'per_state_predictions.csv',predictions)
        print(json.dumps(dict(phase='problem',problem_id=pid,clipped_optimal=clip['optimal'],
            primary_loss=stats['primary_loss'],tightness=stats['tightness'],lp_seconds=lp['lp_optimization_seconds'],
            clipped_seconds=clip['milp_optimization_seconds'])),flush=True)
    aggregates={name:mean_stats(metrics) for name,metrics in metric_rows.items()}
    unchanged=all(digest(Path(p).read_bytes())==h for p,h in hashes.items())
    if not unchanged:
        raise ValueError('Source files changed during experiment')
    summary=dict(complete=True,all_clipped_optima_certified=all(r['clipped_optimal'] for r in rows),
        all_lp_clipped_optima_certified=all(r['lp_clipped_objective_certified'] for r in rows),
        preflight_seconds=preflight_seconds,problems=len(rows),evaluated_states=sum(r['evaluated_states'] for r in rows),
        non_goal_states=sum(r['non_goal_states'] for r in rows),goal_states=sum(r['goal_states'] for r in rows),
        aggregate=aggregates,lp_optimization_seconds=sum(r['lp_optimization_seconds'] for r in rows),
        clipped_optimization_seconds=sum(r['clipped_optimization_seconds'] for r in rows),
        lp_solver_statuses=[r['lp_solver_status'] for r in rows],clipped_solver_statuses=[r['clipped_solver_status'] for r in rows],
        elapsed_seconds=time.perf_counter()-started,weight_limit=limit,selection=checked,source_sha256=hashes,
        sources_unchanged=unchanged,neural_checkpoint_loaded=False,neural_inference_run=False,
        versions=dict(torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__),
        metric_aggregation='Macro mean of per-problem losses, MAE, RMSE, tightness and zero frequency; violation/edge counts summed.',
        representation='Independent bounded linear predicate potentials; unchanged mutex-conservative goal bound and action normalization.',
        optimization_caveat='LP maximizes mean raw h over non-goals; exact mean clipped h requires the separately reported MILP. Neither minimizes regression MSE nor maximizes mean tightness.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    write_report(out,summary,rows)
    print(json.dumps(dict(phase='summary',**{k:summary[k] for k in ('problems','evaluated_states','non_goal_states','all_clipped_optima_certified','aggregate')}),indent=2))
    return summary


def write_report(out,summary,rows):
    a=summary['aggregate']['oracle']
    raw=summary['aggregate']['lp_raw']
    text=f'''# Oracle experiment on the overfit training subset

The experiment evaluates {summary['problems']} independently optimized problems and {summary['evaluated_states']} sampled states ({summary['non_goal_states']} non-goals). No neural checkpoint was loaded and no neural inference or training occurred. Sources, dataset, existing oracle implementation, training pipeline and constraint layer were unchanged.

## Selection and matching checks

The exact subset is reconstructed with the unchanged balanced_subset(load_split(train),10) used by overfit training/evaluation. Ordered IDs are saved in training_problem_ids.json; per-problem sampled-state/predicate hashes are in preflight.json. The server run ID file was {'verified' if summary['selection']['server_problem_ids_verified'] else 'not available locally; identity is reconstructed from the deterministic code and verified release, rather than independently confirmed against the live server file'}. Pass --problem-ids /path/to/server/training_problem_ids.json to require an exact ordered-ID comparison on reproduction. All {summary['evaluated_states']} stored sampled states and their labels/features were independently checked against the offline complete graph; no states were sampled or resplit.

The oracle uses the exact blocksworld_layer compiler. Grounded actions, unit costs, sound mutex closures and the conservative Boolean goal-completion bound are identical. This dataset has exact fixed action changes, so the LP compiler's uncertain-effect auxiliaries are absent. Predicate ordering is unchanged. Evaluation checks exactly the sampled states and their applicable one-step successor edges, including repeated edge occurrences across sample records just as the trainer does. Full-graph checks are separately saved as diagnostics, not substituted into overfit metrics.

## Feasible representation and objective

The existing action_oracle.solve_action_lp is reused without modification. BoundedLPView supplies additional +/-w<=weight_limit rows to its existing compiler; these are weight-box inequalities, not planning actions. Heuristic evaluation always delegates to the unchanged original layer. The limit is {summary['weight_limit']}, just inside the pretrained pointer score range [-8,8], so each coordinate is realizable as an independent finite-logit expected score. The 1e-8 interior margin avoids claiming finite-softmax attainability of exact endpoints. The unrestricted existing LP would otherwise allow weights outside the neural representation.

All feasible normalized neural weight vectors satisfy action transition upper bounds <= costs and absolute weights <=8. Conversely a vector satisfying these constraints is a fixed point of layer normalization (scale one). The bounded LP therefore matches the closure of that potential family up to the 1e-8 interior margin. It does not model shared-network capacity or compatibility of all predicate logits with one shared backbone: this is an independent per-problem potential oracle, not a promise that KEV can attain these weights jointly.

The existing continuous LP maximizes the mean RAW heuristic on evaluated non-goals. The requested mean CLIPPED heuristic is not generally a continuous LP: maximizing sum(max(raw,0)) requires choosing activation regions. To avoid claiming equivalence, a separate mixed-integer linear program (MILP) chooses those regions with one binary indicator per evaluated non-goal. This changes the optimizer, not the potential representation, goal/action constraints or clipping. No pairwise potentials are introduced. Its goal auxiliaries z<=w,z<=0 can only lower the bound; monotonicity of the objective in that bound makes the global maximum equivalent to evaluating the true conservative bound. Box-derived big-M constants do not use cost labels. Every solution is replayed through the exact FP64 layer. Exact clipped global optima certified for all problems: {summary['all_clipped_optima_certified']}.

The LP solutions themselves attain the certified maximum mean clipped heuristic for all ten problems: {summary['all_lp_clipped_optima_certified']}. Certification compares each replayed LP objective against the MILP dual upper bound at tolerance 1e-6. The two objectives are nevertheless reported separately because they need not agree on other datasets. The LP solutions' macro primary MSE is {raw['primary_loss']:.9g}, MAE {raw['mae']:.9g}, mean per-problem RMSE {raw['rmse']:.9g}, and tightness {raw['tightness']:.9g}. A linear raw objective is not silently described as a clipped oracle. Maximizing mean h does not necessarily minimize MSE or maximize mean h/h*, so none of those secondary metrics is claimed globally optimal.

The main per-problem/state results and oracle_weights use the continuous LP solution whenever it is certified optimal for the clipped objective; the MILP witness is saved separately. In this run, {sum(row['oracle_solution']=='LP' for row in rows)} of {len(rows)} main solutions are certified continuous-LP solutions.

## Aggregate oracle results

| Metric | Value |
|---|---:|
| Primary MSE | {a['primary_loss']:.9g} |
| MAE | {a['mae']:.9g} |
| Mean per-problem RMSE | {a['rmse']:.9g} |
| Tightness | {a['tightness']:.9g} |
| Zero non-goal frequency | {a['zero_non_goal_frequency']:.9g} |
| Admissibility violations | {a['admissibility_violations']} |
| Consistency violations | {a['consistency_violations']} |
| Goal-state violations | {a['goal_state_violations']} |
| Sampled consistency edges | {a['consistency_edges']} |
| LP optimization seconds | {summary['lp_optimization_seconds']:.6g} |
| Clipped MILP optimization seconds | {summary['clipped_optimization_seconds']:.6g} |

Metrics reuse potential_loss, action_oracle.measurements and the trainer's mean_stats. Regression metrics use ALL sampled states; tightness and zero frequency use non-goals. Each problem contributes equally to macro averages regardless of sample count. Reported RMSE is mean per-problem RMSE, not pooled RMSE. Counts are summed. Numerical violation tolerance is 1e-7. All exact labels are reverse-BFS costs, not timeout bounds. Aux/total loss are supplied for direct comparison but were not optimization objectives.

## Solver and reproducibility

Continuous solver statuses: {summary['lp_solver_statuses']}. Clipped solver statuses: {summary['clipped_solver_statuses']}. Status zero means optimal; any time-limited clipped result remains explicitly uncertified, with an incumbent, bound and gap. LP and MILP use SciPy HiGHS, one solver thread. Version/provenance hashes and durations are in summary.json. Per-problem solver messages, LP residuals, clipping gaps, weights and normalization are in oracle_weights/. Per-state outputs preserve each original state index and atom set.

Reproduce from the repository root:

```bash
.venv-oracle/bin/python -m experiments.oracle_overfit --config configs/potential/overfit.yaml --out potential-runs/oracle-overfit-reproduction
```

Optionally add --problem-ids /path/to/server/training_problem_ids.json. Dependencies are the existing CPU PyTorch environment plus requirements-oracle.txt. No pretrained model dependencies are imported. preflight.json is written before optimization. Offline enumeration is used solely for independent exact-label and guarantee diagnostics, never as an extra constraint on the optimization.
'''
    (out/'diagnostic_report.md').write_text(text)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/potential/overfit.yaml')
    ap.add_argument('--out',default='potential-runs/oracle-overfit')
    ap.add_argument('--problem-ids')
    ap.add_argument('--time-limit',type=float,default=120)
    a=ap.parse_args()
    if a.time_limit<=0:
        ap.error('--time-limit must be positive')
    run(a.config,a.out,a.problem_ids,a.time_limit)


if __name__=='__main__':
    main()
