"""Offline signed-potential LP using only compiled grounded-action constraints.

No search or state-space enumeration occurs in this module. See the separate
small-instance regression harness and README for proofs and assumptions.
"""
import time
import warnings
import numpy as np
import torch
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix, hstack, vstack

TOLERANCE = 1e-7


def features(record):
    predicates = record['grounded_predicates']
    return np.asarray([[float(p in set(s['predicates'])) for p in predicates]
                       for s in record['sampled_states']], dtype=np.float64)


def solve_action_lp(layer, sampled_features, time_limit=60, tolerance=TOLERANCE):
    """Solve precisely the layer's unit-scale feasible problem (generic STRIPS).

    Variables: free w; z_j<=min(w_j,0) at unknown goal atoms;
    u_j>=max(w_j,0) for uncertain additions; v_j>=max(-w_j,0)
    for uncertain deletions. Fw+Au+Dv<=cost for each grounded action.
    Auxiliaries introduce no extra predicate interactions or pairwise features.
    """
    started = time.perf_counter()
    x = np.asarray(sampled_features, dtype=float)
    p = len(layer.predicates)
    if x.ndim != 2 or x.shape[1] != p or not len(x) or not np.isin(x, [0, 1]).all():
        raise ValueError('Require nonempty Boolean sampled feature matrix')
    fixed = layer.fixed_effect_matrix.detach().cpu().numpy()
    add = layer.uncertain_add_matrix.detach().cpu().numpy()
    delete = layer.uncertain_delete_matrix.detach().cpu().numpy()
    unknown = np.flatnonzero(layer.goal_unknown.detach().cpu().numpy())
    added = np.flatnonzero(add.any(axis=0))
    deleted = np.flatnonzero(delete.any(axis=0))
    k, a, d = len(unknown), len(added), len(deleted)
    size = p + k + a + d
    action = hstack([csr_matrix(fixed), csr_matrix((len(fixed), k)),
                     csr_matrix(add[:, added]), csr_matrix(delete[:, deleted])], format='csr')
    row_indices, column_indices, values = [], [], []
    # z-w<=0, w-u<=0, -w-v<=0, plus variable bounds z<=0,u>=0,v>=0.
    for row, (coordinate, auxiliary, sign) in enumerate(
            [(int(j), p+i, -1) for i,j in enumerate(unknown)] +
            [(int(j), p+k+i, 1) for i,j in enumerate(added)] +
            [(int(j), p+k+a+i, -1) for i,j in enumerate(deleted)]):
        row_indices.extend([row, row]); column_indices.extend([coordinate, auxiliary])
        values.extend([sign, 1 if row < k else -1])
    linking = csr_matrix((values, (row_indices, column_indices)), shape=(k+a+d, size))
    matrix = vstack([action, linking], format='csr')
    costs = layer.action_costs.detach().cpu().numpy()
    rhs = np.r_[costs, np.zeros(k+a+d)]
    objective = np.r_[x.mean(axis=0)-layer.goal_true.detach().cpu().numpy(), -np.ones(k), np.zeros(a+d)]
    bounds = [(None,None)]*p + [(None,0)]*k + [(0,None)]*(a+d)
    build_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads', category=OptimizeWarning)
        result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method='highs',
                         options=dict(threads=1, time_limit=time_limit, primal_feasibility_tolerance=1e-9,
                                      dual_feasibility_tolerance=1e-9))
    seconds = time.perf_counter() - started
    if not result.success or result.status != 0:
        raise RuntimeError(f'Action LP not optimal: {result.status}: {result.message}')
    weights = torch.tensor(result.x[:p], dtype=layer.goal_true.dtype, device=layer.goal_true.device)
    states = torch.tensor(x, dtype=weights.dtype, device=weights.device)
    with torch.no_grad():
        output = layer(weights, states)
        action_bounds = layer.transition_upper_bounds(output.weights)
        maximum = float(torch.clamp_min(action_bounds-layer.action_costs, 0).max()) if len(costs) else 0.
    objective_error = abs(output.raw_heuristic.mean().item() + result.fun)
    residual = float(np.maximum(matrix @ result.x-rhs, 0).max(initial=0))
    if residual > tolerance or maximum > tolerance or objective_error > tolerance or output.scale.item() > 1+tolerance:
        raise ValueError(f'LP/layer disagreement: residual={residual}, action={maximum}, objective={objective_error}, scale={output.scale.item()}')
    if k and not np.allclose(result.x[p:p+k], np.minimum(result.x[unknown], 0), atol=tolerance, rtol=0):
        raise ValueError('Conservative goal auxiliaries do not attain their bound')
    return weights, output, dict(solver_status=int(result.status), solver_message=result.message,
        solver_objective=float(-result.fun), solver_iterations=int(result.nit),
        lp_build_seconds=build_seconds, lp_optimization_seconds=seconds,
        predicates=p, actions=len(costs), auxiliary_variables=k+a+d, constraints=matrix.shape[0],
        unknown_goal_predicates=k, uncertain_add_predicates=a, uncertain_delete_predicates=d,
        max_lp_residual=residual, max_normalized_action_excess=maximum, objective_layer_error=objective_error)


def measurements(predictions, labels, tolerance=TOLERANCE):
    h, y = np.asarray(predictions), np.asarray(labels)
    if h.shape != y.shape or not len(y) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Invalid evaluation labels')
    non_goal = y > 0
    error = h-y
    return dict(states=len(y), non_goal_states=int(non_goal.sum()),
                absolute_error_sum=float(np.abs(error).sum()), squared_error_sum=float((error**2).sum()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
                tightness_sum=float((h[non_goal]/y[non_goal]).sum()),
                tightness=float((h[non_goal]/y[non_goal]).mean()) if non_goal.any() else None,
                zero_non_goal_count=int(np.sum(non_goal & (h <= tolerance))),
                zero_non_goal_frequency=float(np.mean(h[non_goal] <= tolerance)) if non_goal.any() else None,
                admissibility_violations=int(np.sum(error > tolerance)),
                max_admissibility_excess=float(np.maximum(error,0).max(initial=0)))


def median_call_seconds(function, groups=5, repeats=20):
    for _ in range(5):
        function()
    timings = []
    for _ in range(groups):
        started = time.perf_counter_ns()
        for _ in range(repeats):
            function()
        timings.append((time.perf_counter_ns()-started)/1e9/repeats)
    return float(np.median(timings))
