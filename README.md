# Exact planning dataset generation

Python 3.10+ on Ubuntu; CPU only, Python standard library only. No PDDLGym, simulator, or reinforcement learning dependency.

Install Fast Downward if you do not already have a built installation:

```bash
sudo apt-get install git cmake g++ make python3
 git clone https://github.com/aibasel/downward.git
cd downward
./build.py release
```

Run these commands from this repository, setting the actual planner path:

```bash
export FD=/path/to/downward/fast-downward.py
python3 -m unittest discover -s tests -v
# First validate a small run.
python3 -m planning_dataset.pipeline --fd "$FD" --out pilot --problems 10 --max-blocks 4 --labeler reverse-bfs
# Production generation; all initial problems still use astar(lmcut()).
python3 -m planning_dataset.pipeline --fd "$FD" --out dataset --problems 1000 --labeler reverse-bfs --workers 8
# Alternative: a separate optimal FD search for each uncached sampled state.
python3 -m planning_dataset.pipeline --fd "$FD" --out dataset-fd --problems 1000 --labeler fd --workers 8
```

Repeat an identical command to resume. Worker count may change on resume; other configuration must match. Use a fresh directory for a different seed, count, labeler, planner path or sampling configuration. Only one coordinator may own an output directory. Interruptions can lose the current problem's work, but previously committed records and exact labels survive. Failed problems are excluded and retried on resume; an incomplete run exits nonzero. Inspect `failures.json` for reasons. A crashed coordinator may leave temporary working directories that can be removed after all workers stop.

## Design and guarantees

The adapter imports `Task` and `run_task` from the existing `run_fd_benchmarks.py`, preserving its commands, limits and metrics. Every planner call has a fresh temporary directory and uses exactly `astar(lmcut())`, without an alias. Successful exit, no timeout, a unit-cost plan certificate, matching reported cost/length, applicable plan actions, and achievement of the original goal are required. No satisficing or failed results become labels. Optimality follows from this fixed optimal search configuration; plan replay additionally checks correctness. Use a trusted Fast Downward installation and a new output directory when replacing its binary.

Initial tower arrangements and complete/partial goals are generated deterministically. Counts cycle evenly through 3–6 blocks by default. Goals are subsets of valid tower states, making every generated task solvable in standard Blocksworld. Tasks with goals already achieved are skipped. Uniqueness is by the exact named-object initial/goal specification, not by graph isomorphism under block renaming. Equivalent renamed tasks can occur across splits; no identical problem specification crosses splits.

Up to 50 distinct states are sampled by replaying optimal actions, random applicable actions, and short random deviations from optimal states. All have a reachable construction, and physical Blocksworld invariants are checked before labeling. Sampling reserves space for the different sources; small state spaces or a finite sampling budget may yield fewer than 50 states. Provenance may include multiple sources. Original goal predicates are used for every label.

Reverse BFS enumerates the complete reachable directed graph, reverses its actual action edges, and starts BFS from **all** goal-satisfying states. This handles partial goals correctly and does not assume actions are invertible. It rejects oversized graphs (`--bfs-limit`, default 100000), rather than silently returning incomplete distances. It checks its initial-state distance against the optimal FD plan. Memory scales with graph edges per worker; lower `--workers` for larger domains. All actions currently cost one. The default FD labeler uses SQLite cached exact costs; BFS also records labels and checks any existing cached value.

`model.py` provides reusable positive STRIPS actions, plan replay and reverse BFS. `blocks.py` supplies domain PDDL, grounding, generation, validation and problem serialization. `planner.py` and the generator currently select this adapter explicitly. To add Logistics, Gripper or Depot, implement their adapter and route these calls to it; a general PDDL parser and arbitrary action costs are not implemented.

## Artifacts and durability

- `train.jsonl`, `validation.jsonl`, `test.jsonl`: deterministic 80/10/10 splits by shuffled problem ID. All states from a problem stay together. For ten problems this is 8/1/1.
- `records/<problem_id>.json`: authoritative atomic per-problem checkpoints. Each contains `problem_id`, `domain_pddl`, `problem_pddl`, `objects`, `grounded_predicates`, `initial_state`, `goal_predicates`, `optimal_cost`, and `sampled_states`. Each sampled state contains `predicates`, `optimal_cost_to_go`, `sources`, and `label_method`. Atoms are strings such as `on b0 b1`; absent atoms are false.
- `plans/<problem_id>.json`: original optimal action sequence and cost, saved separately before the problem commit.
- `manifest.json`: configuration, domain fingerprint and deterministic task list.
- `cache.sqlite`: WAL database of verified costs keyed by version, domain, objects, original goal and state. Shared safely by workers; scoped to the output directory.
- `checkpoint.json`: committed count and split sizes. `failures.json`: latest attempt's rejected tasks.
- `work/`: isolated planner workspaces, normally removed when each call finishes.

The coordinator exports JSONL periodically (at most once every two seconds during completions) and at shutdown using replacement files; on resume it regenerates exports from committed records. Files are flushed and fsynced before rename. This supports process interruption; it does not promise filesystem-wide transactional recovery after hardware failure. Keep generated artifacts and cache files intact; resume assumes local committed data has not been externally modified. Reproducibility applies to tasks, sampling and splits, rather than wall time or planner tie-breaking across different builds. These exact labels can supervise heuristic learning; admissibility of a learned model still requires the appropriate constraints or verification.

## Executed validation in this workspace

Eight unit tests passed, including graph Bellman distances, invalid states/actions, invalid planner certificates, deterministic generation, split integrity, and cached recovery after a simulated interruption. Real Fast Downward and reverse-BFS pilot runs agreed on all 359 sampled labels across ten small problems. The production run generated 1,000 problems (250 each with 3, 4, 5 and 6 blocks), 42,948 sampled states, and 800/100/100 problem splits.

Recheck generated artifact integrity or compare labelers:

```bash
python3 -m tests.audit_dataset dataset-1000
python3 tests/compare_runs.py pilot-v2-bfs pilot-v2-fd
```

## Offline oracle potential benchmark

This experiment fits an independent potential to **each problem**, using its sampled states as the objective distribution. It measures representation capacity with oracle access to the domain and goal; it is not a learned model or a held-out generalization score. It combines all source splits for this offline measurement and reports results separately for each block count. The source dataset is read-only.

Install the optional scientific dependencies into a local virtual environment:

```bash
python3 -m venv .venv-oracle
.venv-oracle/bin/python -m pip install -r requirements-oracle.txt
.venv-oracle/bin/python -m unittest discover -s tests -v
.venv-oracle/bin/python -m planning_dataset.oracle --dataset dataset-1000 --out oracle-results --workers 8
# Small pilot, or restrict the experiment to one size:
.venv-oracle/bin/python -m planning_dataset.oracle --dataset dataset-1000 --out oracle-results-pilot --limit-per-size 3 --workers 4
.venv-oracle/bin/python -m planning_dataset.oracle --dataset dataset-1000 --out oracle-results-six --blocks 6
```

The workspace's executed experiment used Python 3.13, NumPy 2.5.5 and SciPy 1.18.1 in `.venv-oracle`. System Python can still run the base pipeline without SciPy; oracle unit tests are explicitly skipped when SciPy is absent.

For predicate indicator vector `phi(s)`, define signed potential `P(s) = phi(s) @ w`. There is one unrestricted real weight per grounded predicate and one unrestricted scalar `L`. The LP solved by `scipy.optimize.linprog(method="highs")` is:

```text
maximize    L - mean_sample(phi(s)) @ w
subject to  (phi(t) - phi(s)) @ w <= 1   for every legal unit-cost transition s -> t
            L - phi(g) @ w <= 0         for every goal-satisfying state g
bounds      w[p], L in (-infinity, infinity)
output      h(s) = max(0, L - phi(s) @ w)
```

`L <= min_goal P(g)` is a valid goal-potential lower bound, so raw values at all goals are nonpositive and the clipped heuristic is zero. For any edge, `raw(s)-raw(t) = P(t)-P(s) <= 1`; taking the maximum with the consistent zero heuristic preserves consistency. Telescoping along a path to a zero-valued goal proves admissibility. This sign convention is equivalent to using negated weights and a goal-potential upper bound.

The objective uses **unclipped values**, as requested. Ground-truth cost labels are not LP constraints or objective coefficients: they are verified by exhaustive BFS and used for evaluation. The complete state graph includes held-block configurations and all satisfying completions of partial goals. Identical feature-difference constraints are deduplicated for the LP; all actual legal edges are checked afterward. Every accepted solve must return an optimal status, satisfy the LP, have zero goal heuristics, and pass full-graph consistency/admissibility checks at tolerance `1e-7`. The solver feasibility tolerances are `1e-9`. No weight regularization or artificial weight bounds are imposed; potentials can be nonunique because of feature dependencies and optimal faces. Clipped metrics can vary across equally optimal raw solutions or solver versions.

`oracle-results/results.jsonl` saves one record per problem: signed weights, lower bound, optimal objective, solver status, per-problem metrics, full-graph verification counts, and each sampled state's raw/clipped prediction and exact label. `summary.json` records aggregate metrics by size, input SHA-256 hashes, library versions, timing, and whether every requested problem completed. Results flush after each solve; an existing result file is not overwritten. Failed solves stop the experiment and leave an explicitly incomplete summary; use a fresh directory to rerun.

MAE and RMSE include sampled goal states. Tightness is the mean `h(s)/h*(s)` over sampled **non-goal** states, where one is exact. Zero frequency is the fraction of sampled non-goal states with `h(s) <= 1e-7`. Primary metrics weight sampled states equally within each size; macro averages across problems are also saved. Consistency violations count full-graph edges with `h(s)-h(t)>1+1e-7`; admissibility violations count states with `h(s)>h*(s)+1e-7`. Full-graph evaluations repeat a graph for each distinct problem goal and potential.

LP solving belongs only to this offline module. Neither dataset generation nor eventual KEV inference imports the oracle. A fixed saved potential can be evaluated by a predicate dot product, subtraction and clipping, with no LP at inference time. This benchmark does not implement or alter KEV inference.

Executed oracle results (250 independent problem LPs per size; all 1,000 optimal):

| Blocks | Samples | MAE | RMSE | Mean tightness | Zero non-goal fraction | Consistency/admissibility violations |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 5,491 | 0.665817 | 1.415629 | 0.875890 | 0 / 4,987 | 0 / 0 |
| 4 | 12,457 | 0.763747 | 1.600052 | 0.882409 | 3 / 11,786 | 0 / 0 |
| 5 | 12,500 | 0.754640 | 1.597523 | 0.901768 | 4 / 12,088 | 0 / 0 |
| 6 | 12,500 | 0.922640 | 1.842672 | 0.883566 | 11 / 11,929 | 0 / 0 |

All 14 unit tests executed and passed in the SciPy environment. Full verification checked 5,239,000 transition instances and 2,017,500 problem-state pairs, with zero full-graph admissibility or goal-zero violations at tolerance. Maximum LP constraint excess was `4.44e-16`; maximum goal heuristic was `2.78e-16` (floating-point roundoff). Recomputed saved-weight predictions and aggregation matched saved results, and input JSONL hashes remained unchanged. The full parallel experiment took approximately 1.40 seconds in this environment, excluding dependency installation, tests and pilot.

These are per-problem oracle optima for the sampled raw-potential objective, not proof of generalization or an upper bound on a differently optimized clipped metric. Residual errors demonstrate limits of these fitted linear potentials on this objective and sample distribution. The earlier dataset audit's cross-split state-goal and renaming overlaps remain present; this offline per-problem experiment does not rely on split independence.

## Differentiable constraint layer (no KEV integration)

`planning_dataset/constraints.py` contains only PyTorch tensor operations and static grounded STRIPS compilation. It imports no oracle, LP solver, search routine or enumerator. This layer is independent of the optional SciPy experiment. Install CPU PyTorch into the existing environment:

```bash
.venv-oracle/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-oracle/bin/python -m unittest discover -s tests -v
# Offline validation only; needs the earlier SciPy dependencies and saved oracle weights.
.venv-oracle/bin/python -m planning_dataset.constraint_benchmark --dataset dataset-1000 --oracle oracle-results/results.jsonl --out constraint-results-final
```

The layer takes grounded predicate ordering, `Action` objects and positive/negative goal predicates. `blocksworld_layer(record)` supplies sound domain mutexes, recognizes a complete positive goal using the existing structural validator, and compiles the problem without searching its state space. For a genuinely complete assignment use `complete_goal=True` (all unspecified predicates false); do not mark a partial assignment complete. For another STRIPS domain, supply that domain's grounded actions and only mutex groups that are proven sound invariants. No arbitrary PDDL parser is added.

```python
import torch
from planning_dataset.constraints import blocksworld_layer, ragged_forward

layer = blocksworld_layer(record)  # default float64, CPU
predicates = record['grounded_predicates']
w = torch.randn(len(predicates), dtype=torch.float64, requires_grad=True)
states = torch.tensor([
    [float(p in sample['predicates']) for p in predicates]
    for sample in record['sampled_states']
], dtype=torch.float64)
labels = torch.tensor([
    sample['optimal_cost_to_go'] for sample in record['sampled_states']
], dtype=torch.float64)
output = layer(w, states, labels)
output.mse.backward()  # gradient reaches w through normalization, bound and clipping
# output.weights, .scale, .goal_lower_bound, .raw_heuristic, .heuristic, .mse
```

For different predicate counts, create one compiled module per problem and call `ragged_forward(layers, weight_vectors, state_matrices, label_vectors)`. It returns the per-problem outputs plus a scalar, state-weighted MSE. For equal predicate counts, one module accepts batched weights `(..., P)` and shared `(S, P)` or matching batched `(..., S, P)` states. Modules and tensors must have the same device/dtype; `.to(...)` supports float32 as well as the verified float64 CPU setting. States must be Boolean predicate features; the caller is responsible for legal states and sound problem metadata.

### Consistency normalization

The nominal grounded matrix has `D[a,p]=1` for add effects, `-1` for deletes and zero otherwise. In Blocksworld every add is guaranteed false and every delete true before its action, by the supplied mutex/precondition facts. Thus `D[a] @ w` is the exact potential change for every applicable transition, and normalization is

```text
scale = max(1, max_a D[a] @ w / cost[a])
w_normalized = w / scale
```

This preserves already consistent oracle weights. The general STRIPS compiler additionally handles redundant effects: an add may already be true or a delete already false. It compiles fixed changes and uncertain add/delete masks. Their safe upper bound is `U_a(w) = fixed[a]@w + uncertain_add[a]@relu(w) + uncertain_delete[a]@relu(-w)`. Using `max_a U_a(w)/cost[a]` guarantees the same property without enumerating source states. Blindly using the nominal matrix for such actions would not suffice. Action costs must be strictly positive; zero-cost actions and overlapping add/delete effects are explicitly rejected.

### Conservative goal bound

After positive/negative goals and sound mutex implications identify required true and false predicates, let `U` denote the unknown predicates. The inference bound is

```text
L_box = sum_{p required true} w_normalized[p]
      + sum_{p in U} min(0, w_normalized[p])
h(s) = relu(L_box - phi(s) @ w_normalized)
```

This minimizes over independent Boolean assignments of unknown predicates, a superset of legal goal completions, so it is a valid lower bound on every legal goal potential. It is exact for complete assignments. All goal heuristics are zero; consistency follows from normalized potential changes and is preserved by clipping with the zero heuristic. Admissibility follows by telescoping consistency along a goal-reaching path. These are real-arithmetic guarantees; numerical tests use tolerance `1e-7`. Nonfinite inputs/intermediates are rejected instead of producing an uncertified heuristic.

The implementation uses differentiable tensor operations, including the normalization denominator. Max/min/ReLU are piecewise differentiable, with PyTorch subgradients at ties. No tensor is detached inside the layer. Hard clipping can create flat regions: an attached computation graph does not imply a nonzero gradient for every input. Replacing the final ReLU with a positive softplus would break goal-zero and admissibility guarantees, so no such replacement is made.

### Executed constraint experiment

The final run is in `constraint-results-final/summary.json` and `results.jsonl`. All 1,000 problems and all saved oracle weights were tested, along with three seeded Gaussian weight vectors per problem at standard deviations 0.1, 1 and 10. Full graph checking was **offline only**, as was the exact bound `L_exact = min_goal P(g)`. The benchmark reads saved LP weights and does not solve any new LP. The inference layer never calculates `L_exact` for partial goals by enumeration.

| Blocks | Exact-bound oracle tightness | Conservative with mutexes | Loss (percentage points) | Conservative MSE | Conservative zero non-goal frequency |
|---|---:|---:|---:|---:|---:|
| 3 | 87.59% | 67.40% | 20.19 | 3.966673 | 13.90% |
| 4 | 88.24% | 71.36% | 16.88 | 5.357949 | 13.24% |
| 5 | 90.18% | 74.99% | 15.18 | 6.245780 | 12.48% |
| 6 | 88.36% | 60.90% | 27.46 | 12.790280 | 28.12% |

Normalization itself caused **zero measured tightness loss**; maximum per-state change using the exact offline bound was `1.78e-15`. Conservative and exact predictions agreed for all 497 complete/fully determined goals. Losses occurred for partial goals. Removing goal mutex propagation (while retaining action mutexes and recognition of complete goals) further reduced tightness to 35.38%, 50.39%, 55.34% and 44.02%. These comparisons retain the original LP weights; they do not reoptimize weights for the conservative goal relaxation. The relaxed bound is sensitive to the particular signed-weight representation, including invariant/gauge shifts that leave legal-state potentials equivalent.

| Blocks | Random-weight MSE | Random tightness | Random zero non-goal frequency | Nonzero MSE gradients / trials |
|---|---:|---:|---:|---:|
| 3 | 16.577969 | 3.98% | 65.79% | 591 / 750 |
| 4 | 25.826699 | 3.71% | 63.02% | 599 / 750 |
| 5 | 37.632707 | 3.01% | 63.22% | 621 / 750 |
| 6 | 48.312116 | 2.32% | 70.47% | 487 / 750 |

Every random backward pass had finite gradients. Of 3,000 trials, 2,298 had nonzero MSE gradients; in all remaining 702, every sampled non-goal heuristic was clipped to zero. This is a real optimization limitation for future training. Analytic finite-difference gradient checks separately exercised active normalization, signed unknown-predicate contributions, clipping and MSE. The 22-test suite passed, including ragged batches, complete/partial goals, general STRIPS redundant effects, dtype handling, and the previous pipeline/oracle tests.

Across the oracle-reference, exact-bound, conservative, no-goal-mutex baseline and random variants, the experiment checked 36,673,000 transition instances and 14,122,500 state instances, with **zero** consistency, admissibility, goal-zero or invalid-bound violations at tolerance. Source dataset JSONL hashes remained unchanged. Results are per-problem offline diagnostics and do not establish learned-model generalization. KEV is not integrated or modified.

## Oracle optimized for the conservative bound

The second oracle fits weights to the **same conservative bound used by the inference layer**, including goal mutex propagation. It does not reuse exact-goal-bound-optimal weights as its solution. Its objective, consistent with the first oracle experiment, is average **unclipped** heuristic:

```text
maximize  (goal_true - mean_sample(phi)) @ w + sum_unknown z[p]
subject to D @ w <= 1
           z[p] <= w[p], z[p] <= 0 for unknown predicates
           w unrestricted
```

Each `z` has a positive coefficient in maximization, making it equal to `min(w[p],0)` at optimum. This represents the conservative bound exactly without enumerating goal completions. All LP operations remain in `planning_dataset/conservative_oracle.py`; all graph verification remains offline. `constraints.py` and its inference mechanism are unchanged.

```bash
.venv-oracle/bin/python -m unittest discover -s tests -v
.venv-oracle/bin/python -m planning_dataset.conservative_oracle --out conservative-oracle-results
# Reproduce the extended 1,000-step check of the remaining stalled diagnostic:
.venv-oracle/bin/python experiments/extend_auxiliary_diagnostic.py
```

The run solved all 1,000 LPs to optimality and verified every resulting heuristic against the complete state graph. Dataset input hashes were unchanged. Results and signed weights are in `conservative-oracle-results/results.jsonl`; aggregates are in `summary.json`. `--previous` and `--exact-oracle` identify the earlier conservative-evaluation and exact-oracle artifacts used only as comparison baselines. New LP constraints and coefficients do not use optimal cost labels. Labels are used for validation and gradient diagnostics.

| Blocks | Previous conservative tightness | Reoptimized tightness | Improvement (percentage points) | Non-goal zero frequency, previous → new |
|---|---:|---:|---:|---:|
| 3 | 67.40% | 86.80% | +19.40 | 13.90% → 0.0000% |
| 4 | 71.36% | 87.88% | +16.52 | 13.24% → 0.0255% |
| 5 | 74.99% | 89.87% | +14.88 | 12.48% → 0.0248% |
| 6 | 60.90% | 87.94% | +27.04 | 28.12% → 0.1090% |

| Blocks | Complete goals: count / tightness | Partial goals: count / tightness | Previous partial-goal tightness |
|---|---:|---:|---:|
| 3 | 95 / 86.76% | 155 / 86.82% | 54.52% |
| 4 | 136 / 89.25% | 114 / 86.11% | 48.31% |
| 5 | 149 / 91.63% | 101 / 87.20% | 49.62% |
| 6 | 117 / 91.57% | 133 / 84.58% | 32.50% |

Complete-goal results were unchanged. There were zero per-problem raw-objective regressions and zero measured per-problem tightness regressions. Compared to the original exact-goal oracle, residual overall tightness gaps are about 0.79, 0.36, 0.30 and 0.41 percentage points, respectively. The raw objective does not directly maximize the ratio metric, so these results should not be interpreted as a general monotonicity guarantee for tightness. All reoptimized and diagnostic heuristics had zero consistency, admissibility, goal-zero and invalid-bound violations at tolerance `1e-7`.

### Auxiliary unclipped-loss investigation

The same seed-42 Gaussian vectors at standard deviations 0.1, 1 and 10 reproduced all 702 flat primary-MSE gradients out of 3,000 trials. Every sampled non-goal raw heuristic was **strictly negative** in those cases (the largest was `-0.00015614`), so clipping locally has zero derivative. This is saturation, not a detached graph or a missing normalization derivative. Max/min ties can also be nonsmooth, but did not account for these observed dead-gradient cases.

The offline auxiliary loss is `mean_non_goal((raw_heuristic - exact_cost_to_go)**2)`; the combined diagnostic objective is `clipped_MSE + 0.1 * auxiliary`. Excluding goals avoids forcing a valid negative raw value at a goal to zero. The auxiliary changes weight optimization only; it does not change the heuristic used by inference. All 3,000 auxiliary and combined gradients were finite and nonzero, restoring a gradient in all 702 formerly flat cases. This is an observed result, not a guarantee of nonzero gradients at every possible weight vector.

Forty paired diagnostics (ten distinct problems per size, one selected dead-gradient start each) optimized independent free predicate vectors with Adam, learning rate 0.05, for 100 steps. These are intentionally selected saturation cases, not a representative accuracy estimate or KEV training.

| Blocks | Clipped-MSE-only tightness | Combined-loss tightness | MSE, clipped-only → combined | Escaped after 100 steps |
|---|---:|---:|---:|---:|
| 3 | 0% | 68.31% | 14.4045 → 3.9095 | 9 / 10 |
| 4 | 0% | 51.29% | 21.9680 → 7.7306 | 10 / 10 |
| 5 | 0% | 73.29% | 29.7460 → 4.5701 | 10 / 10 |
| 6 | 0% | 64.33% | 45.8400 → 10.1348 | 10 / 10 |

Clipped MSE alone escaped zero of 40 starts. The remaining combined-loss case started at weight standard deviation 10; its auxiliary decreased while its primary MSE stayed flat through 100 steps. An extended run escaped at step **119** and reached **89.44% tightness** and **0.6561 MSE** at step 1,000, with no heuristic violations. See `extended_diagnostic.json`. This supports a clipping/optimization-budget explanation in this case; no general convergence claim is made.

The full **26-test suite executed and passed**, including the conservative LP epigraph formulation, complete-goal handling, auxiliary finite-difference gradient checks and connected all-goal zero loss. No KEV weights, model or inference path were integrated or fine-tuned.

## Sokoban dataset generation

The Sokoban extension is separate from all Blocksworld data and oracle artifacts. It reuses `Task`/`run_task`, strict unit-cost plan verification, `ProcessPoolExecutor` (eight workers), SQLite WAL cost caching, atomic per-problem commits, JSONL exports and checkpoints. Existing Blocksworld generation behavior is unchanged. It adds `solve_text` to the planner adapter for domain-independent PDDL input and validated replay callbacks.

Install `g++` and a built Fast Downward installation; generation itself uses only the Python standard library. Upstream source is vendored under `vendor/sokoban/`, with attribution, the pinned revision and a documented inclusive-index fix. See its README and GPL notice. The new pipeline compiles the upstream generator into its own output directory.

```bash
export FD=/path/to/downward/fast-downward.py
# Required pilot: independently solve every retained sampled state with FD.
python3 -m planning_dataset.sokoban_pipeline --fd "$FD" --out sokoban-pilot --problems 10 --verify-all
python3 -m planning_dataset.sokoban_validate sokoban-pilot
# Full set: 250 problems per configuration, exact BFS where feasible.
python3 -m planning_dataset.sokoban_pipeline --fd "$FD" --out sokoban-1000 --problems 1000 --workers 8
python3 -m planning_dataset.sokoban_validate sokoban-1000
# Force the optimal-FD labeling fallback for a small test.
python3 -m planning_dataset.sokoban_pipeline --fd "$FD" --out sokoban-fallback-check --problems 1 --samples 8 --graph-limit 1
```

Repeat the same command to resume; worker count can change. Matching configuration and seed are enforced, one coordinator owns each output directory, failed problem attempts remain in `failures.jsonl`, and append-only `planner_calls/<id>.jsonl` logs retain planner outcomes across retries. An accepted record is committed only after its deadlock sidecar and plan. Shared cache entries identify domain, geometry, goal and state; only verified finite costs enter `costs`. Proven unsolvability is stored separately in `statuses`; incomplete/timeout results are never cached as either exact costs or infinite values. A no-op resume preserves the original elapsed time. After an interrupted run, the reported elapsed time describes the finishing invocation, not a reconstructed cumulative run time.

### Representation and upstream reuse

Configurations are 5×5/one box, 5×5/two boxes, 6×6/two boxes and 6×6/three boxes. Dimensions are the full usable coordinate grid, bounded externally; they do not include an extra enclosing wall ring. Interior and boundary cells can be walls. Boxes are interchangeable, so a goal means every target cell contains a box. The upstream typed adjacency/clear/move/push structure is adapted to the aggregate predicate `box-at`, with implicit **unit cost for both walking and pushing**. It does not optimize pushes alone. The robot's cell is `clear` in this representation because `clear` means no box.

The upstream generator fixes goals along an edge and permits only one box at size six. We use its one-box wall layouts as seeds, perturb walls, require connected floor geometry, choose new goals, and construct initial states by random reverse walking and pulling. Every such construction retains a legal forward solution witness; independent optimal searches still verify original costs. Upstream processes are isolated with time limits, and failures are recorded as generation rejections. Generated problems vary wall count/shape, targets, robot and box positions, reverse-construction length, and optimal difficulty. This is a customized upstream-derived distribution, not the original IPC suite.

`Board` in `sokoban.py` provides compact state transitions, predicate serialization, replay, static dead-square analysis and graph labeling. For an original state, the pipeline enumerates **every forward-reachable state**, including pushes into irreversible traps; it reverses actual directed edges and starts BFS from all satisfying states. States not reached by this multi-source backward search are proven unsolvable/deadlocks for that goal. Static single-box reverse-push analysis identifies a sound subset; the remaining proven deadlocks include multi-box and robot-access failures. No deadlock is pruned during complete graph enumeration.

The default graph cap is 100,000 states per problem. Crossing the cap discards the incomplete BFS labels and switches to fresh optimal `astar(lmcut())` searches for uncached sampled states. Static dead squares are still excluded; FD exit codes 10/11 are treated as proved unsolvability, while code 12 (incomplete) and timeout/resource failures remain **unverified**. With fallback graphs, deadlock sidecars explicitly declare `complete: false`: neither exact reachable counts nor complete deadlock frequencies are claimed. All original problems also receive an FD solve, even when BFS succeeds.

Sampling replays optimal paths, takes random applicable actions, and perturbs optimal trajectories. Complete-graph sampling restarts after deadlock transitions. In fallback mode, individually unverified/dead states are excluded; a problem may therefore retain fewer than 50 samples. Finite sampling budgets can also yield fewer samples in small or constrained solvable regions. Exact-label regression records contain no infinite costs.

### Schema, split isolation and artifacts

Required Blocksworld JSONL fields are preserved, including domain/problem PDDL, grounded predicates, initial and goal predicates, original optimal cost, and grouped sampled states with exact cost, provenance and method. An additional `sokoban` metadata object identifies board geometry, compact initial state, counts, split and graph completeness. `objects` lists floor cells and four directions. Static adjacency atoms are included in state features. No modifications to the existing Blocksworld/oracle datasets are made.

A canonical **wall/floor geometry** key minimizes over all eight square rotations/reflections, ignoring box count, goals and initial state. Its deterministic hash assigns a split. Consequently, any repeated layout or rotated/reflected equivalent stays in one split, including when reused across box-count configurations. Splits are approximately 80/10/10 rather than forced exact problem counts. Transform-equivalent problems within a split are permitted; uniqueness is by exact geometry/goal/initial specification. Complete goal/initial equivalence is not needed for split ownership.

New artifacts include `deadlocks/<id>.json` with compact `[robot_cell, sorted_box_cells]` states, and `planner_calls/<id>.jsonl` with durable outcome/timing information. Cell indices equal `row*n+column`. Complete deadlock sidecars list every proven unsolvable reachable state; partial sidecars distinguish static/FD proofs from unverified states. Regression JSONL, separate plans, manifest, checkpoint, cache and summary follow the earlier pipeline's conventions. `sokoban_validate.py` checks uniqueness, PDDL/schema consistency, state validity, saved plan replay, recomputed BFS distances for complete graphs, sidecar membership and transformed-layout split isolation. For fallback records, exactness relies on their successful optimal FD certificates; the validator does not silently claim exhaustive graph verification.

### Executed pilot and scaling report

The pilot generated 10 problems and 496 finite sampled labels in **15.13 seconds**. All 496 cost labels agreed with independent Fast Downward optimal searches, including goal-state cost zero. There were no pilot timeouts or rejected FD calls. Read-only validation found no invalid states, duplicate samples, BFS label mismatches or split layout overlap.

| Configuration | Pilot problems | Reachable states | Proven deadlock states | Deadlock frequency |
|---|---:|---:|---:|---:|
| 5×5, one box | 3 | 1,058 | 702 | 66.35% |
| 5×5, two boxes | 3 | 2,109 | 1,756 | 83.26% |
| 6×6, two boxes | 2 | 18,377 | 12,848 | 69.91% |
| 6×6, three boxes | 2 | 1,554 | 1,074 | 69.11% |

The pre-scale report estimated roughly 25 minutes if every full-dataset label were independently FD-verified, or **1–5 minutes** for BFS labeling plus original-problem FD checks. These figures were reported before starting the full run. The resulting 1,000-problem run took **61.31 seconds**, including 3.77 seconds for compilation/task generation, and produced **46,102 labels**. There are 250 problems per configuration, with 784/96/120 train/validation/test problems and **943 unique canonical layouts**. Layout overlap between every split pair is zero.

| Configuration | Problems | Labels | Complete-graph reachable states | Complete-graph deadlocks | FD fallback problems |
|---|---:|---:|---:|---:|---:|
| 5×5, one box | 250 | 11,223 | 70,360 | 42,000 | 0 |
| 5×5, two boxes | 250 | 11,025 | 282,830 | 226,187 | 0 |
| 6×6, two boxes | 250 | 12,029 | 1,120,538 | 863,139 | 0 |
| 6×6, three boxes | 250 | 11,825 | 3,977,994 | 3,557,477 | 12 |

Deadlock statistics exclude the 12 incomplete fallback graphs. Full generation made 1,460 planner calls: 1,455 returned verified optima; five returned incomplete code 12 and were excluded and recorded as unverified. No timeouts occurred. The forced-cap fallback test independently compared its six retained FD labels with a subsequently enumerated graph and found exact agreement. The 31-test suite executed and passed, covering walking/pushing unit costs, Bellman distances, multi-source goals, reverse-construction witnesses, state validation and all eight layout symmetries, alongside existing tests. Original Blocksworld JSONL and oracle/constraint-result hashes were verified unchanged. No KEV integration or oracle optimization was run for Sokoban.

## Sokoban LP oracles and constraint-layer evaluation

`oracle.py` now dispatches Sokoban records to a separate offline implementation, preserving its original Blocksworld path. `conservative_oracle.optimize()` also dispatches by record metadata. The inference implementation remains in the existing **`constraints.py`** (plural), with an added `sokoban_layer(record)` factory; it does not import or run LP, search or graph enumeration. No pairwise potentials or KEV training were added.

```bash
# Representative ten-problem pilot, including cost extremes and a generation fallback.
.venv-oracle/bin/python -m planning_dataset.oracle --domain sokoban --dataset sokoban-1000 --out sokoban-oracle-pilot-final --sokoban-count 10 --workers 2
# Full experiment: both oracle objectives and both sets of weights through the layer.
.venv-oracle/bin/python -m planning_dataset.oracle --domain sokoban --dataset sokoban-1000 --out sokoban-oracle-results --sokoban-count 1000 --workers 2
.venv-oracle/bin/python -m unittest discover -s tests -v
```

Choose a fresh output directory for each run. Each completed problem is saved atomically in `records/`; `results.jsonl` and `summary.json` summarize the attempted run and explicitly flag incomplete experiments. The oracle experiment does not silently skip a graph exceeding its cap. Its default validation cap is **250,000 states**, sufficient for these small boards and higher than the generation budget; therefore all twelve generation-fallback instances receive exhaustive validation here. Graphs are compactly indexed; chunked checks verify every edge's preconditions and exact effects against separately grounded STRIPS actions. No deadlock transition is pruned.

### Invariants and oracle formulations

Sound Sokoban invariants include one robot, fixed box count, `clear(cell) == not box-at(cell)`, robot/box mutual exclusion, and fixed adjacency. At a goal the number of occupied targets equals the conserved box count, fixing **all** box and clear predicates. Only the robot's non-target location remains unspecified. The layer propagates these facts into required-true/false masks and retains the same conservative independent-Boolean bound for unknown robot predicates.

The exact-goal oracle constrains `L <= phi(g) @ w` for **every physically legal goal completion**, including robot locations not reachable from the particular initial state. These completions can be constructed directly from the target locations and possible robot cells. The conservative oracle uses the same `z <= w`, `z <= 0` formulation as the Blocksworld second oracle, optimizing the actual layer bound. Both maximize average **unclipped** heuristic on sampled states; exact labels are validation/evaluation data, not objective coefficients or constraints.

Both LPs impose unit-cost consistency on **all grounded legal action effects**, including effects occurring only in deadlocked or initially unreachable configurations. All actual forward-reachable transitions are independently verified afterward, including transitions into and within deadlocks. Signed weights remain unrestricted. The two weight sets are evaluated with their oracle bound, normalized weights plus an exact offline bound, and the actual conservative inference bound: six evaluation variants in total. Only the latter uses the inference layer's production bound.

Every finite label is recomputed via multi-source reverse BFS. Dead states carry internal distance `-1` and are excluded from all finite error/ratio metrics; they retain all transition constraints. Sidecar membership is verified for both complete and partial generation sidecars. The five formerly unverified FD-code-12 states are now independently proved unsolvable by exhaustive validation, recorded in the new validation report without modifying source artifacts.

### Executed pilot and complete validation

The final ten-problem pilot completed both LPs in **2.18 seconds** with two workers, validating 436 sampled labels, 213,659 reachable states and 611,428 transitions. It used about **465 MiB peak aggregate PSS**, or **959 MiB aggregate RSS** counting shared pages repeatedly. It passed feasibility and guarantee checks before the full run started.

The complete experiment solved **2,000 LPs** to optimality across all 1,000 problems in **50.88 seconds**, including source inspection, graph construction/validation, LPs and six-way heuristic evaluation (excluding interpreter/import startup). Peak aggregate memory was approximately **683 MiB PSS / 1,094 MiB summed RSS**, sampled at 50 ms. PSS apportions shared memory; the RSS sum counts shared pages once per process. Per-problem worker RSS is separately sampled at 10 ms and includes Python/PyTorch, inherited memory and allocator retention, not only incremental graph storage.

Validation covered **6,943,664 reachable states**, comprising **979,522 solvable states** and **5,964,142 deadlocks**, and all **46,102 sampled labels**. It verified **19,190,268 transitions**, of which **16,554,992 touch deadlocks**. All six variants had zero consistency, raw-consistency, admissibility or goal-zero violations at tolerance `1e-7`. The maximum LP constraint residual was `9.77e-15`. All **35 tests executed and passed**, including new deadlock masking, invariant grounding, goal completions, label/sidecar rejection and preserved Blocksworld behavior. Hashes of all **6,038 protected data/result files** were unchanged; every train/validation/test canonical-layout overlap remains zero.

### Results on sampled finite labels

Tightness is mean `h/h*` on solvable non-goal samples; MAE/RMSE include solvable goal samples. Zero frequency excludes goals and deadlocks. Each configuration contains 250 problems.

| Configuration | Oracle objective | Tightness | MAE | RMSE | Non-goal zero frequency |
|---|---|---:|---:|---:|---:|
| 5×5, 1 box | Exact bound | 60.28% | 2.1840 | 3.3673 | 2.263% |
| 5×5, 1 box | Conservative bound | 60.29% | 2.1842 | 3.3679 | 2.215% |
| 5×5, 2 boxes | Exact bound | 60.44% | 2.4847 | 3.8350 | 2.237% |
| 5×5, 2 boxes | Conservative bound | 60.45% | 2.4855 | 3.8367 | 2.226% |
| 6×6, 2 boxes | Exact bound | 61.73% | 3.1025 | 4.6051 | 2.247% |
| 6×6, 2 boxes | Conservative bound | 61.75% | 3.1019 | 4.6043 | 2.277% |
| 6×6, 3 boxes | Exact bound | 60.48% | 3.4785 | 5.3325 | 1.970% |
| 6×6, 3 boxes | Conservative bound | 60.48% | 3.4788 | 5.3318 | 1.950% |

Normalization preserved both oracles: maximum prediction change using normalized exact-bound weights was `8.35e-14`, and passing conservative-optimized weights through the actual layer changed predictions by at most `1.78e-14`. Passing the original exact-optimized weights through the conservative bound instead reduced tightness to **36.45%, 33.41%, 32.89% and 34.78%**. Reoptimization is necessary to avoid this representation-dependent loss.

The LP objective values agreed within `8.89e-15` for every problem. With the Sokoban goal invariants, the only remaining relaxation is the robot's exactly-one location. A common shift of all robot predicate weights preserves legal-state heuristic differences and action changes; it can make the minimum allowed robot weight zero and all allowed robot weights nonnegative. In that representation, the conservative bound equals the exact minimum. This explains why the second LP can recover the exact raw objective here. Small differences in clipped error/tightness reflect nonunique optimal potentials and an objective that maximizes raw means, not the ratio metric.

### Difficulty and resources

Difficulty is defined **before evaluation** from original optimal walk-plus-push cost: easy 1–5, medium 6–12, hard ≥13. These are cost bins, not claims about search expansions or human difficulty.

| Configuration | Easy: count / conservative tightness | Medium: count / conservative tightness | Hard: count / conservative tightness |
|---|---:|---:|---:|
| 5×5, 1 box | 124 / 58.66% | 114 / 61.11% | 12 / 63.48% |
| 5×5, 2 boxes | 116 / 57.84% | 103 / 61.51% | 31 / 62.62% |
| 6×6, 2 boxes | 79 / 57.01% | 112 / 62.95% | 59 / 63.83% |
| 6×6, 3 boxes | 92 / 55.31% | 92 / 62.60% | 66 / 62.60% |

| Configuration | Mean complete per-problem experiment | Summed exact LP time | Summed conservative LP time | Maximum observed worker RSS |
|---|---:|---:|---:|---:|
| 5×5, 1 box | 0.0286 s | 0.785 s | 0.577 s | 352.6 MiB |
| 5×5, 2 boxes | 0.0329 s | 0.771 s | 0.570 s | 352.6 MiB |
| 6×6, 2 boxes | 0.0928 s | 0.989 s | 0.667 s | 352.6 MiB |
| 6×6, 3 boxes | 0.2220 s | 0.958 s | 0.673 s | 379.0 MiB |

Per-problem time includes validation, both LPs and all layer variants; summed LP times are worker wall times, not end-to-end parallel runtime. Full metrics/resources for every configuration × difficulty × method, plus grid-only aggregates, are in the summary and CSV exports. Aggregates are state-weighted within the reported group, matching the earlier Blocksworld convention.

Existing Blocksworld exact-oracle tightness was **87.59–90.18%**, and conservative-reoptimized tightness was **86.80–89.87%**, substantially higher than Sokoban's approximately 60–62%. Existing Blocksworld exact-oracle MAE/RMSE ranges were **0.666–0.923 / 1.416–1.843**. This is an unpaired domain comparison with different states, costs and difficulty distributions; it does not isolate a single causal difference. Earlier Blocksworld runs did not record comparable memory, and their runtimes used different validation/diagnostic workloads, so no memory or speedup ratio is claimed.

Artifacts under `sokoban-oracle-results/` include `summary.json`, per-problem weights/checks in `records/` and `results.jsonl`, `metrics.csv`, `resources.csv`, `difficulty_summary.json`, `grid_resources.json`, `validation_report.json`, and `blocksworld_comparison.json`. `experiments/report_sokoban_oracles.py` recreates these derived exports and checks the preserved `protected_hashes.json` audit baseline. No original Blocksworld/Sokoban data or prior oracle result is rewritten.

## Separate pairwise potential oracle (ten-problem pilot)

`planning_dataset/pairwise_oracle.py` is a separate offline implementation. No existing linear oracle or constraint-layer source was modified. It uses exactly the ten representative problems listed in `sokoban-oracle-pilot-final/manifest.json`, retaining the same 436 finite samples and sample distribution. No pairwise inference layer or KEV training was added, and the full 1,000-problem pairwise experiment has **not** been run.

```bash
.venv-oracle/bin/python -m planning_dataset.pairwise_oracle --dataset sokoban-1000 --selection sokoban-oracle-pilot-final/manifest.json --out pairwise-oracle-pilot-final --workers 2 --lp-time-limit 180
.venv-oracle/bin/python -m unittest discover -s tests -v
.venv-oracle/bin/python experiments/report_pairwise_oracle.py
```

Use a fresh output directory. Every completed model and problem is saved atomically. An LP failure/timeout remains explicitly uncertified; it cannot be included as a verified optimum. `--lp-time-limit` bounds each compact LP solve. The default method is the exact compact formulation below; the separate explicit-edge/cutting-plane helper is retained for cross-checking. Earlier interrupted exploratory explicit-edge runs are not part of the final pilot results or its runtime.

### Feature families and safe reductions

For binary grounded predicate indicators, the model is `P(s)=sum_i w_i phi_i(s)+sum_{i<j} v_ij phi_i(s) phi_j(s)` and `h(s)=max(0,L-P(s))`. We fit four classes: linear, linear plus robot–box products, linear plus box–box products, and full pairwise. All potential weights and `L` are unrestricted signed reals. The objective is the same average **unclipped** heuristic used by the existing oracle. Labels are used for validation and finite-cost metrics, not as LP target inequalities.

Static adjacency contributes only constants or copies of dynamic features and is removed. `clear(x)=1-box-at(x)` eliminates clear singles and all clear interactions without losing quadratic expressiveness, up to constants already represented by the one-hot robot indicators and goal offset. Diagonal products equal their single predicates; robot–robot pairs and same-cell robot–box pairs are mutually exclusive. All distinct box–box pairs vanish with one box.

Additional exact reductions use a reference floor cell `t`, conserved box count `k`, and one robot. They remove redundant robot–box row/column terms and one remaining interaction:

```text
R_t B_b = B_b - sum_{r!=t} R_r B_b
R_r B_t = k R_r - sum_{b!=t,r} R_r B_b
sum_{r!=t,b!=t,r} R_r B_b = k(1-R_t) - B_t
```

For box–box terms, reference-cell products and one remaining product are removed using:

```text
B_i B_t = (k-1) B_i - sum_{j!=i,t} B_i B_j
sum_{i<j, i,j!=t} B_i B_j = k(k-1)/2 - (k-1) B_t
```

The retained single weights still have harmless fixed-count gauge freedom; weight counts denote actual signed potential parameters, not matrix rank. Tests compare feature spans against unreduced quadratic indicators and compare compact LP optima with explicit full-edge LPs, including three-box cases. No observed-only pair filtering or arbitrary parameter bounds are used.

### Exact transition and goal constraints

For every legal transition, the exact condition is `(Phi(s')-Phi(s)) @ theta <= 1`, using changes in **both** singles and pair products. Pair changes depend on other box positions, so using a context-free add/delete matrix would be incorrect.

The oracle enumerates **all physically legal states** on each board at its conserved box count, including initially unreachable states and deadlocks. It computes exact distances by multi-source reverse BFS from every physically legal goal completion. All original finite sample labels must match those distances. Exact goal constraints are `L <= Phi(g) @ theta` for every goal-satisfying state (target boxes fixed, every allowed robot location). Deadlock states are excluded from error/ratio metrics but retain all consistency constraints.

The production LP uses an exact compact representation of the complete transition system. A move/push has a fixed potential-change term plus one coefficient per remaining box. For `m` other boxes, the worst legal change adds the sum of the `m` largest coefficients. This maximum is represented exactly by:

```text
sum_top_m(c) = min_tau [m*tau + sum_j max(c_j-tau,0)]
u_j >= c_j-tau, u_j >= 0
fixed_change + m*tau + sum_j u_j <= 1
```

For a walk, `m=k`; for a push, one box is fixed by the action and `m=k-1`. The candidate cells exclude the robot/action's fixed box/destination cells. For `m=1`, direct inequalities for each candidate cell suffice; for `m=0`, only the fixed change remains. This is an exact robust counterpart over all legal box placements, not sampled contexts, push-only costs, or an approximation. LP threshold/slack auxiliaries are **not** potential weights. Every resulting solution is independently verified against all explicit state transitions. An explicit-edge solver remains available as `solve_model_edges()` for independent comparisons.

### Executed results

All **40 LP models** (four families × ten problems) reached optimality and passed full verification. The final certified run took **14.12 seconds** with two workers, excluding interpreter/import startup and exploratory solver probes. The pilot checked **376,526 legal states**, including **339,653 deadlocks**, and **1,047,434 legal transitions per model family**. Every saved weight vector and sample prediction was independently reconstructed in a final artifact audit. All **41 tests executed and passed**. All **7,053 protected code/data/result files**, including the existing oracle and constraint source files, retained identical hashes.

| Model family | Tightness | MAE | RMSE | Potential weights per problem | Summed LP time | Max sampled worker RSS |
|---|---:|---:|---:|---:|---:|---:|
| Reduced linear control | 58.26% | 4.6697 | 7.2120 | 34–64 | 0.024 s | 91.5 MiB |
| Linear + robot–box | 90.83% | 1.5304 | 4.2960 | 273–993 | 2.919 s | 98.1 MiB |
| Linear + box–box | 59.56% | 4.3968 | 6.5482 | 36–528 | 0.217 s | 100.1 MiB |
| Full pairwise | 95.88% | 0.7252 | 2.3008 | 307–1,457 | 15.651 s | 108.9 MiB |

The saved unchanged linear baseline on these exact ten problems has **58.18% tightness, 4.6674 MAE and 7.2252 RMSE**. The reduced linear control's raw objective matched that baseline within `5.33e-15` for every problem, proving the feature reduction preserved the optimization problem. Small differences in clipped metrics reflect nonunique LP optima; the LP maximizes the raw mean, not tightness or MSE. Full pairwise improves tightness by **37.70 percentage points** over the saved baseline; robot–box alone improves it by **32.65 points**.

LP times are summed worker solve times across ten problems, excluding assembly, state enumeration and verification; they can exceed parallel wall time. Memory is per-worker process RSS, sampled every 10 ms during a model, including libraries, full graph data and allocator retention from earlier models. It is neither summed multi-process memory nor model-only allocation. Per-problem RSS increases, LP auxiliary counts, model runtimes and exact signed parameter counts are included in `per_problem.csv`. The original static/redundant-weight linear implementation uses more nominal parameters than this equivalent reduced control.

| Configuration | Problems | Linear control | Robot–box | Box–box | Full pairwise |
|---|---:|---:|---:|---:|---:|
| 5×5, 1 box | 2 | 55.87% | 100.00% | 55.87% | 100.00% |
| 5×5, 2 boxes | 2 | 55.86% | 96.41% | 55.86% | 97.86% |
| 6×6, 2 boxes | 3 | 67.17% | 93.45% | 67.34% | 95.25% |
| 6×6, 3 boxes | 3 | 51.08% | 77.53% | 55.54% | 92.45% |

The one-box checks behave as expected: distinct box–box products vanish and robot–box features can represent arbitrary legal one-box state values. The selected oracle solutions fit all sampled one-box costs exactly; no claim is made that fitting sampled states maximizes every unsampled state value. Three-box problems retain error even with full quadratic features. This is a small per-problem oracle pilot, not a generalization or full-dataset result.

All model families had **zero** raw consistency, clipped consistency, admissibility, goal-zero and LP-feasibility violations at tolerance `1e-7`. Non-goal zero-heuristic frequencies were **0.811%, 0%, 0.811%, 0%**, respectively. Metrics use the original 436 finite samples (370 non-goal states), weighted equally across samples; deadlock states contribute constraints but no finite errors.

Final artifacts live in `pairwise-oracle-pilot-final/`: `summary.json`, `comparison.csv`, `per_problem.csv`, `validation_report.json`, per-model `models/` and per-problem `records/`, including all signed weights, feature definitions and exact goal bounds. The separate `pairwise-oracle-pilot/` directory is an interrupted exploratory explicit-edge run and is marked incomplete; it must not be used as the final experiment.

## Larger Blocksworld scalability experiment

`planning_dataset/scalability.py` is a separate entry point that reuses the existing
Blocksworld adapter, STRIPS replay, benchmark runner, atomic JSON saves and JSONL
split export. The original 3–6-block pipeline, Sokoban implementations, oracles and
constraint layers remain unchanged.

```bash
python3 -m planning_dataset.scalability \
  --fd /home/samin/autonomy_stack_ros_humble/fast_downward/fast-downward.py \
  --out blocksworld-scalability --workers 2
python3 -m experiments.audit_blocksworld_scalability blocksworld-scalability
```

The default experiment generates ten problems each with 8, 10, 12, 15 and 17
blocks. Deterministic shuffled block orders and randomized tower partitions cover
single tall towers and multiple towers, with at least `max(3, blocks // 3)` changed
support relations. Both initial and target configurations satisfy physical
Blocksworld invariants; complete target tower states guarantee solvability in
this domain. Exact named initial/goal duplicates and repeated named configurations
are rejected. This does not claim uniqueness up to arbitrary block renaming.

Each problem gets an isolated planner working directory. Fast Downward runs
`astar(lmcut())` with a 300-second overall CPU limit and an 8192-MiB address-space
limit; a separate watchdog also enforces a 300-second wall deadline (50-ms polling).
The coordinator caps workers by available memory, reserving 4 GiB in its worker
calculation. The wall deadline includes translation and search. Runtime includes
planner launch, translation, search and shutdown. Failed or resource-limited
searches never supply labels. Attempt JSON records distinguish timeouts, memory
failures, other planner failures and verification failures; exit code 24 records
both time and memory exhaustion. Logs and raw plan certificates are retained.

A successful search must exit zero and provide a matching unit-cost certificate,
reported plan cost/length, executable action sequence and achieved original goal.
Up to 50 unique states are selected evenly along that verified optimal trajectory,
including both endpoints. Every label equals the remaining number of unit-cost
actions. A cheaper suffix would contradict optimality of the complete plan, so
these labels are exact without additional searches or reverse BFS. Random walks
and perturbed states are deliberately excluded from this experiment.

`problems/` contains all generated PDDL problems, including unsolved problems.
`records/` and the existing-format train/validation/test JSONL exports contain
only verified solved problems. `plans/` holds replayed action sequences;
`runs/<id>/logs/blocks/` holds planner output and original certificates;
`attempts/` holds per-problem status/resource metrics. `summary.json` is refreshed
after every completion. Splits are assigned deterministically over all generated
problem IDs; failed problems can reduce the final split sizes. All states from a
problem remain in its split. These splits are not a claim of renaming isolation.

Repeat the identical command to resume. Completed attempts, including timeouts
and memory failures, are retained and skipped; interrupted uncommitted attempts
are rerun. A kernel file lock excludes concurrent coordinators. Configuration
changes require a fresh output directory. Worker count can change on resume.

Memory reports distinguish FD-reported search peak memory from sampled resident
memory summed across the planner process tree (driver, translator and search,
sampled every 50 ms). The latter can miss very short peaks. Plan-length statistics
use solved problems only; runtime and memory statistics include all attempts.

Observed results for the completed 50-problem run (two workers, unchanged limits):

| Blocks | Generated | Solved | Plan length min / mean / max | Runtime mean / max (s) | Timeouts | Memory failures | Predicates/problem | Labels | Peak sampled RSS (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 10 | 10 | 14 / 20.60 / 26 | 0.18 / 0.33 | 0 | 0 | 81 | 216 | 40.82 |
| 10 | 10 | 10 | 18 / 23.60 / 34 | 0.52 / 2.15 | 0 | 0 | 121 | 246 | 41.39 |
| 12 | 10 | 10 | 18 / 30.40 / 42 | 33.62 / 233.60 | 0 | 0 | 169 | 314 | 155.34 |
| 15 | 10 | 3 | 34 / 34.67 / 36 | 225.55 / 299.16 | 7 | 0 | 256 | 107 | 141.82 |
| 17 | 10 | 2 | 38 / 39.00 / 40 | 245.68 / 299.17 | 8 | 0 | 324 | 80 | 134.57 |

All 50 attempts completed: 35 optimal plans, 15 timeouts, no memory or other
failures, and 963 exact labels. The final independent audit passed for every
generated configuration, saved plan, label and exported split. Twelve targeted
unit/integration tests passed, including process-tree wall timeout enforcement
and recovery after an interrupted commit. A real no-op resume scheduled no
planner calls and left all 126 checked result/configuration files byte-identical.
All 35 protected pre-existing dataset export and implementation files retained
their original SHA-256 hashes. Search time is the observed bottleneck:
optimal success drops at 15 and 17 blocks despite low memory consumption.
No resource limit was increased. Detailed artifacts are under
`blocksworld-scalability/`, including `summary.json`, `metrics.csv`,
`validation_report.json`, `resume_report.json` and `preservation_report.json`.

## LAMA-first comparison on the same 50 larger Blocksworld problems

`planning_dataset/lama_scalability.py` reads the existing `blocksworld-scalability/`
manifest and PDDL files without generating problems or changing the optimal
experiment. Results are separate in `blocksworld-lama-first/`.

```bash
python3 -m planning_dataset.lama_scalability
python3 -m experiments.audit_blocksworld_lama blocksworld-lama-first
```

The run uses the installed Fast Downward `lama-first` alias, two memory-aware
workers, a 300-second CPU/wall deadline and an 8192-MiB address-space limit.
A saved launcher moves `--alias lama-first` before the PDDL inputs because the
shared benchmark runner places aliases after inputs. The original runner is
unchanged. Per-problem logs show the resolved FF/landmark lazy-greedy search.
The preliminary driver-argument rejection run is marked invalid and excluded.

| Blocks | Solved | Plan length min / mean / max | Runtime mean / max (s) | Peak sampled RSS (MiB) | FD search peak (MiB) |
|---|---|---|---|---|---|
| 8 | 10/10 | 14 / 26.0 / 36 | 0.1436 / 0.1492 | 40.41 | 10.61 |
| 10 | 10/10 | 18 / 35.6 / 72 | 0.1467 / 0.1521 | 35.78 | 10.75 |
| 12 | 10/10 | 24 / 52.2 / 86 | 0.1500 / 0.1567 | 40.97 | 10.89 |
| 15 | 10/10 | 46 / 70.2 / 96 | 0.1810 / 0.2343 | 42.76 | 11.26 |
| 17 | 10/10 | 44 / 83.4 / 138 | 0.1881 / 0.2016 | 43.58 | 11.59 |

All 50 problems solved; no timeouts, memory failures or invalid plans occurred.
Runtime includes launch, translation and search. RSS is sampled every 50 ms over
each planner process tree and may miss brief peaks; FD-reported search memory
is retained separately.

| Blocks | Known-optimum comparisons | Mean extra actions | Mean relative gap | Maximum extra actions |
|---|---|---|---|---|
| 8 | 10 | 5.40 | 25.57% | 16 |
| 10 | 10 | 12.00 | 50.13% | 48 |
| 12 | 10 | 21.80 | 69.91% | 56 |
| 15 | 3 | 15.33 | 44.12% | 18 |
| 17 | 2 | 12.00 | 30.79% | 12 |

Absolute gap is `LAMA cost - known optimal cost`; relative gap is that
difference divided by the known optimum. The table averages the per-problem
gaps only over the 35 problems with verified optimal references. Five LAMA plans
match their known optimum; 30 are longer. For the seven 15-block and eight
17-block problems without an optimal reference, costs are verified upper bounds
and gap fields remain null. They are not exact cost-to-go labels.

`plans/<id>.json` retains each first solution with its actions, complete replayed
trajectory, original state/goal, cost, upper bound and optional known-optimum
comparison. `all_plans/` retains every verified emitted certificate as JSON,
and `runs/` retains raw certificates and logs. `comparison.csv` supplies all 50
per-problem costs and gaps; `metrics.csv` and `summary.json` provide size summaries.
Results are committed incrementally. Repeat the same command to resume; a real
no-op resume verified zero pending calls and unchanged saved results.

The final replay/comparison audit passed for all 50 plans, and the three new
gap/validation tests passed. Every file in the optimal experiment and all 35
previously protected dataset/implementation files retained its SHA-256 hash.
No new problems, constraint changes, oracle changes or KEV training were added.

## Action-level linear potential oracle on larger Blocksworld problems

The offline, domain-independent LP is in `planning_dataset/action_oracle.py`.
`planning_dataset/action_oracle_benchmark.py` runs the existing 35 optimally
solved larger Blocksworld problems and their 963 exact labels, after a small-only
regression gate. It reads no LAMA costs. No existing oracle, constraint layer,
Blocksworld/Sokoban implementation or dataset was changed.

```bash
.venv-oracle/bin/python -m planning_dataset.action_oracle_benchmark
.venv-oracle/bin/python -m experiments.audit_action_oracle blocksworld-action-oracle
PYTHONPATH=tests .venv-oracle/bin/python -m unittest test_action_oracle test_constraints test_conservative_oracle -v
```

### Mathematical formulation and assumptions

Let `phi(s)` be Boolean grounded-predicate features and `w` one unrestricted signed
weight per predicate. Write `P(s) = phi(s) @ w` and
`h(s) = max(0, L(w) - P(s))`. For goal atoms known true `T`, known false `F`, and
unknown `U`, use exactly the existing layer's conservative Boolean-relaxation bound:

```
L(w) = sum(p in T, w[p]) + sum(p in U, min(w[p], 0)).
```

`L(w)` is no greater than the potential of any legal goal completion. Unknown
atoms are relaxed independently, so this can be weaker than enumerating legal
goals. Complete assignments must be recognized soundly; unspecified atoms of a
partial goal cannot simply be treated as false.

For each grounded action, compile known-true/false source atoms from its
preconditions and supplied sound mutex invariants. An add effect known false
changes by `+1`; a delete effect known true changes by `-1`. Effects already true
when added or already false when deleted change by zero. Unknown additions can
change by zero or `+1`; unknown deletions by zero or `-1`. Let `D[a]` encode fixed
changes and `A[a]`, `E[a]` the nonnegative uncertain-add/delete incidence rows.
The layer's action potential-change upper bound is

```
B[a](w) = D[a] @ w + A[a] @ max(w, 0) + E[a] @ max(-w, 0).
```

The LP solves

```
maximize  L(w) - mean(sampled phi) @ w
subject to B[a](w) <= cost[a]          for every grounded action a.
```

This maximizes the average **unclipped** heuristic, not MSE or clipped tightness.
Exact cost labels are used only for evaluation and validation. The LP linearizes
piecewise-linear terms with univariate auxiliary variables:

```
z[p] <= w[p], z[p] <= 0               for unknown goal predicates
u[p] >= w[p], u[p] >= 0               for uncertain additions
v[p] >= -w[p], v[p] >= 0              for uncertain deletions
D[a] @ w + A[a] @ u + E[a] @ v <= cost[a].
```

The objective uses `sum(z)` for unknown goal atoms. Each `z` is maximized and
therefore attains `min(w,0)`. Because uncertain-effect incidence coefficients are
nonnegative, feasible `u,v` project onto exactly the action-bound feasible set;
they can always be replaced by their smallest permitted positive parts. These
auxiliaries are not pairwise predicate features. The large Blocksworld tasks
have complete goals and fixed effects, so **no auxiliaries are needed** there:
the LP has exactly one signed variable per predicate and one row per action.

The formulation assumes finite Boolean positive-precondition STRIPS actions,
disjoint add/delete effects, finite positive action costs, sound supplied mutexes,
legal sampled states, and a correctly specified goal. It supports partial goals
and uncertain effects through the same conservative bounds as the generic layer.
It does not assume arbitrary add-minus-delete changes are always exact.
Blocksworld's adapter supplies sound mutexes that establish all its fixed changes.

For any legal transition `s -> t`, `P(t)-P(s) <= B[a](w) <= cost[a]`, so the raw
heuristic is consistent. Clipping at zero preserves consistency for positive
costs. The goal bound gives `h(g)=0` for every legal goal state. Telescoping along
a finite goal-reaching plan proves admissibility. Large-instance checks certify
all grounded action bounds and the Boolean goal minimum, rather than claiming
that all states or transitions were exhaustively checked.

The existing layer normalizes by
`scale = max(1, max_a B[a](w)/cost[a])`. Action bounds are positively homogeneous,
so normalization always maps into this feasible set, and every feasible vector
is unchanged by normalization. Thus the LP optimizes exactly the inference layer's
possible normalized weights for this raw objective. Every fitted large-instance
vector had scale **1.0**. Actual layer forward outputs, action bounds, goal bounds,
raw objective and finite autograd derivatives were checked independently after
solving. Autograd was only a diagnostic; no optimizer or training was run.

### Small-instance regression

Sixteen existing 3–6-block problems were selected deterministically: two complete
and two partial goals per size, spanning minimum and maximum initial optimal
costs in each group. Only this guarded small-instance harness imports and invokes
the complete-graph oracle. It compares the new LP with both the existing
conservative oracle and the existing graph/exact-goal oracle. Graph-based
admissibility, raw/clipped consistency and goal-zero checks all passed. The new
and existing conservative oracle objectives matched exactly on all 16 cases.

| Blocks | Problems | New tightness | Existing conservative | Existing exact-goal oracle |
|---|---|---|---|---|
| 3 | 4 | 0.867131 | 0.867131 | 0.867131 |
| 4 | 4 | 0.814952 | 0.814952 | 0.814952 |
| 5 | 4 | 0.859160 | 0.859160 | 0.859160 |
| 6 | 4 | 0.824766 | 0.824766 | 0.827780 |

One partial-goal 6-block problem has a conservative raw objective 0.02 below the
exact-goal oracle, accounting for the aggregate tightness difference. Complete-goal
objectives agree with the graph oracle. Multiple LP optima can generally have
different clipped or per-state ratio metrics even when raw objectives agree.

### Larger-instance results

All 35 problems completed with optimal LP status. Tightness is the state-weighted
mean `h(s)/h*(s)` over labeled non-goal states; MAE/RMSE include goals. Frequencies
and violations use tolerance `1e-7`. Predicate/action counts below are per problem.

| Blocks | Problems | States | Predicates | Actions | Tightness | MAE | RMSE | Zero non-goal frequency |
|---|---|---|---|---|---|---|---|---|
| 10 | 10 | 246 | 121 | 200 | 0.838165 | 2.674797 | 4.242641 | 0.0% |
| 12 | 10 | 314 | 169 | 288 | 0.839945 | 3.617834 | 6.027538 | 0.0% |
| 15 | 3 | 107 | 256 | 450 | 0.904794 | 2.429907 | 3.739159 | 0.0% |
| 17 | 2 | 80 | 324 | 578 | 0.901180 | 2.550000 | 3.535534 | 0.0% |
| 8 | 10 | 216 | 81 | 128 | 0.833916 | 2.740741 | 4.721895 | 0.0% |

For every size, labeled-state admissibility violations, grounded-action constraint
violations, sampled one-step consistency violations and goal-zero violations were
all **zero**. The audit verified 8,666 per-problem grounded action constraints,
5,295 sampled-state applicable transitions, all 963 exact labels, all 35 goal-zero
certificates, and 35 finite gradient checks. Larger state spaces were never
recursively enumerated. The 15-/17-block results cover only three/two problems
that the optimal planner solved; they do not establish a trend across arbitrary
large Blocksworld instances or learned-model generalization.

| Blocks | LP mean (ms) | Layer initialization mean (ms) | Normalization mean (us) | Cached evaluation (us/state) | Full layer (us/state) | Peak worker RSS (MiB) |
|---|---|---|---|---|---|---|
| 10 | 2.877 | 16.491 | 40.064 | 0.1191 | 3.7556 | 269.32 |
| 12 | 2.961 | 28.695 | 44.328 | 0.0843 | 3.3059 | 272.17 |
| 15 | 3.211 | 63.688 | 79.287 | 0.0917 | 4.7096 | 278.00 |
| 17 | 3.753 | 91.080 | 149.136 | 0.0971 | 5.9461 | 281.50 |
| 8 | 2.404 | 7.742 | 31.480 | 0.1169 | 3.4314 | 268.20 |

LP timing measures HiGHS optimization alone; LP construction time is retained in
each problem record. Layer initialization includes the existing Blocksworld
factory's action grounding and mutex/matrix compilation. Warmed normalization and
evaluation timings use the median of five groups of 20 calls after five warmups,
with one PyTorch CPU thread and two experiment workers. Evaluation is **amortized
per state in each problem's sample batch**, not single-request latency. Cached
evaluation reuses normalized weights and the goal bound and measures
`relu(L - features @ w)`. Full-layer evaluation invokes the actual differentiable
layer including normalization, bounds and input checks. Separate cached
single-state latency and goal-bound timing are saved in each record.

Fresh spawned workers handle one problem each. Peak RSS uses the Linux
`/proc/self/status` **VmHWM** counter for the current address space and includes
Python/PyTorch/SciPy imports, LP, compilation, validation and timing. Import-time
baseline memory is saved separately. `ru_maxrss` is also retained diagnostically,
but is not used for reported peaks because it can retain the pre-exec fork
parent's memory high-water mark. The separate memory-calibration run is excluded
from final resource statistics. No process or system-wide aggregate peak is
claimed by the per-worker figures.

`blocksworld-action-oracle/records/` contains atomic per-problem checkpoints,
signed weights, actual layer outputs, LP certificates, timings and diagnostics.
`results.jsonl`, `metrics.csv`, `regression.csv` and `summary.json` report results;
`validation_report.json`, `preservation_report.json` and `resume_report.json`
record verification. Repeat the identical command to resume; completed LPs are
skipped and a real no-op resume preserved all result bytes. Protected input and
implementation hashes are checked before and after running.

This is an offline per-problem representation-capacity experiment. Oracle weights
are not KEV targets or training labels. No KEV fine-tuning, pairwise potentials,
new planning problems, or existing constraint/oracle implementation changes were
introduced.

Final verification: all 16 targeted action-oracle, constraint-layer and conservative-oracle tests passed. The artifact audit passed, including 344 protected experiment/source files and the 35 legacy dataset/implementation hashes. A no-op resume left all 39 checked result files byte-identical.
