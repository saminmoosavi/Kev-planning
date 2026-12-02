# Oracle experiment on the overfit training subset

The experiment evaluates 10 independently optimized problems and 284 sampled states (276 non-goals). No neural checkpoint was loaded and no neural inference or training occurred. Sources, dataset, existing oracle implementation, training pipeline and constraint layer were unchanged.

## Selection and matching checks

The exact subset is reconstructed with the unchanged balanced_subset(load_split(train),10) used by overfit training/evaluation. Ordered IDs are saved in training_problem_ids.json; per-problem sampled-state/predicate hashes are in preflight.json. The server run ID file was not available locally; identity is reconstructed from the deterministic code and verified release, rather than independently confirmed against the live server file. Pass --problem-ids /path/to/server/training_problem_ids.json to require an exact ordered-ID comparison on reproduction. All 284 stored sampled states and their labels/features were independently checked against the offline complete graph; no states were sampled or resplit.

The oracle uses the exact blocksworld_layer compiler. Grounded actions, unit costs, sound mutex closures and the conservative Boolean goal-completion bound are identical. This dataset has exact fixed action changes, so the LP compiler's uncertain-effect auxiliaries are absent. Predicate ordering is unchanged. Evaluation checks exactly the sampled states and their applicable one-step successor edges, including repeated edge occurrences across sample records just as the trainer does. Full-graph checks are separately saved as diagnostics, not substituted into overfit metrics.

## Feasible representation and objective

The existing action_oracle.solve_action_lp is reused without modification. BoundedLPView supplies additional +/-w<=weight_limit rows to its existing compiler; these are weight-box inequalities, not planning actions. Heuristic evaluation always delegates to the unchanged original layer. The limit is 7.99999999, just inside the pretrained pointer score range [-8,8], so each coordinate is realizable as an independent finite-logit expected score. The 1e-8 interior margin avoids claiming finite-softmax attainability of exact endpoints. The unrestricted existing LP would otherwise allow weights outside the neural representation.

All feasible normalized neural weight vectors satisfy action transition upper bounds <= costs and absolute weights <=8. Conversely a vector satisfying these constraints is a fixed point of layer normalization (scale one). The bounded LP therefore matches the closure of that potential family up to the 1e-8 interior margin. It does not model shared-network capacity or compatibility of all predicate logits with one shared backbone: this is an independent per-problem potential oracle, not a promise that KEV can attain these weights jointly.

The existing continuous LP maximizes the mean RAW heuristic on evaluated non-goals. The requested mean CLIPPED heuristic is not generally a continuous LP: maximizing sum(max(raw,0)) requires choosing activation regions. To avoid claiming equivalence, a separate mixed-integer linear program (MILP) chooses those regions with one binary indicator per evaluated non-goal. This changes the optimizer, not the potential representation, goal/action constraints or clipping. No pairwise potentials are introduced. Its goal auxiliaries z<=w,z<=0 can only lower the bound; monotonicity of the objective in that bound makes the global maximum equivalent to evaluating the true conservative bound. Box-derived big-M constants do not use cost labels. Every solution is replayed through the exact FP64 layer. Exact clipped global optima certified for all problems: True.

The LP solutions themselves attain the certified maximum mean clipped heuristic for all ten problems: True. Certification compares each replayed LP objective against the MILP dual upper bound at tolerance 1e-6. The two objectives are nevertheless reported separately because they need not agree on other datasets. The LP solutions' macro primary MSE is 3.10548996, MAE 0.803471278, mean per-problem RMSE 1.28892464, and tightness 0.890782813. A linear raw objective is not silently described as a clipped oracle. Maximizing mean h does not necessarily minimize MSE or maximize mean h/h*, so none of those secondary metrics is claimed globally optimal.

The main per-problem/state results and oracle_weights use the continuous LP solution whenever it is certified optimal for the clipped objective; the MILP witness is saved separately. In this run, 10 of 10 main solutions are certified continuous-LP solutions.

## Aggregate oracle results

| Metric | Value |
|---|---:|
| Primary MSE | 3.10548996 |
| MAE | 0.803471278 |
| Mean per-problem RMSE | 1.28892464 |
| Tightness | 0.890782813 |
| Zero non-goal frequency | 0.00350877193 |
| Admissibility violations | 0 |
| Consistency violations | 0 |
| Goal-state violations | 0 |
| Sampled consistency edges | 764 |
| LP optimization seconds | 0.0182209 |
| Clipped MILP optimization seconds | 10.8427 |

Metrics reuse potential_loss, action_oracle.measurements and the trainer's mean_stats. Regression metrics use ALL sampled states; tightness and zero frequency use non-goals. Each problem contributes equally to macro averages regardless of sample count. Reported RMSE is mean per-problem RMSE, not pooled RMSE. Counts are summed. Numerical violation tolerance is 1e-7. All exact labels are reverse-BFS costs, not timeout bounds. Aux/total loss are supplied for direct comparison but were not optimization objectives.

## Solver and reproducibility

Continuous solver statuses: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]. Clipped solver statuses: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]. Status zero means optimal; any time-limited clipped result remains explicitly uncertified, with an incumbent, bound and gap. LP and MILP use SciPy HiGHS, one solver thread. Version/provenance hashes and durations are in summary.json. Per-problem solver messages, LP residuals, clipping gaps, weights and normalization are in oracle_weights/. Per-state outputs preserve each original state index and atom set.

Reproduce from the repository root:

```bash
.venv-oracle/bin/python -m experiments.oracle_overfit --config configs/potential/overfit.yaml --out potential-runs/oracle-overfit-reproduction
```

Optionally add --problem-ids /path/to/server/training_problem_ids.json. Dependencies are the existing CPU PyTorch environment plus requirements-oracle.txt. No pretrained model dependencies are imported. preflight.json is written before optimization. Offline enumeration is used solely for independent exact-label and guarantee diagnostics, never as an extra constraint on the optimization.
