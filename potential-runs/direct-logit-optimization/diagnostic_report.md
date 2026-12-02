# Independent direct logit optimization

This CPU-only diagnostic optimizes independent predicate logits, not KEV parameters. No KEV import, backbone, pretrained checkpoint, oracle weight supervision or pipeline changes are involved.

The sweep ran 18 settings on each of ten problems: initializations ['zero', 'random'], seeds [0, 1, 2], learning rates [0.001, 0.01, 0.1], and 2000 Adam updates per problem. Random logits use N(0,1); each learning rate receives the same starting tensor for a given seed/problem. Zero initialization is deterministic, so its seed repetitions are reproducibility checks.

Each trial has a distinct [predicates,9] FP32 trainable Parameter and independent Adam moments. Trials within a problem share vectorized constraint evaluation for efficiency. Their unchanged losses are summed for backward, so neither their gradients nor Adam epsilon semantics are rescaled by the number of trials. Parameters never share values, gradients, optimizer moments or supervision.

Weights are exactly softmax(logits.float()).double() @ levels.double(), levels [-8,-4,-2,-1,0,1,2,4,8]. Existing blocksworld_layer and potential_loss are imported without changes. Adam uses its default betas/epsilon, no weight decay, no clipping, no scheduler and no early stopping. Only original exact cost-to-go labels supervise updates.

Problem IDs, sampled-state ordering/hashes, predicate ordering, actions and one-step successor scope match the saved bounded-oracle experiment. There are 284 evaluated states, 276 non-goals, 8 goals, and 764 consistency edges per setting. Macro aggregation is identical to overfit: each problem contributes equally; violation and edge counts are summed. RMSE is mean per-problem RMSE.

Curve points include initial step 0 and each 25 updates through 2000 by default. Gradient norms are un-clipped L2 norms with respect to each problem's logits at the same recorded parameter state. Entropy is mean per-predicate Shannon entropy in nats (maximum ln(9)); normalized entropy divides by ln(9). Weight saturation is the fraction of raw expected weights with |w| >=7.6. Probability saturation is the fraction of predicate distributions whose maximum probability is at least .99. Normalization scales come directly from the unchanged layer. Every curve checkpoint, final state and selected-best state is checked for empirical violations. These checks complement the layer guarantees; they are not exhaustive checks of every optimizer iterate.

Best states are chosen independently per problem by lowest combined training loss over all 2001 evaluated iterates. Thus best-step macro metrics may combine different steps across problems; final-step macro metrics always use step 2000. All best states are selected using exact cost-to-go loss only. LP scalar metrics are read only after optimization for reporting/plotting, and oracle weight values are never loaded. Oracle weight files are only hashed as opaque bytes for the immutability audit.

Convergence is descriptive: a problem is labeled plateaued when the sampled total-loss range over the last 250 steps is below 0.1% of its loss at the start of that window. This is not a proof of an optimum. Relative tail improvement and best steps are also recorded.

| Initialization | Seed | LR | Final MSE | Best MSE | Best total | Best tightness | Plateau problems |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0 | 0.001 | 3.546701 | 3.530835 | 3.896201 | 0.883950 | 0 |
| zero | 0 | 0.01 | 3.399422 | 3.251363 | 3.587722 | 0.878524 | 1 |
| zero | 0 | 0.1 | 3.293616 | 3.244022 | 3.579659 | 0.884199 | 1 |
| zero | 1 | 0.001 | 3.546701 | 3.530835 | 3.896201 | 0.883950 | 0 |
| zero | 1 | 0.01 | 3.399422 | 3.251363 | 3.587722 | 0.878524 | 1 |
| zero | 1 | 0.1 | 3.293616 | 3.244022 | 3.579659 | 0.884199 | 1 |
| zero | 2 | 0.001 | 3.546701 | 3.530835 | 3.896201 | 0.883950 | 0 |
| zero | 2 | 0.01 | 3.399422 | 3.251363 | 3.587722 | 0.878524 | 1 |
| zero | 2 | 0.1 | 3.293616 | 3.244022 | 3.579659 | 0.884199 | 1 |
| random | 0 | 0.001 | 4.459303 | 4.456175 | 4.916676 | 0.852872 | 0 |
| random | 0 | 0.01 | 3.389066 | 3.340827 | 3.686596 | 0.885811 | 1 |
| random | 0 | 0.1 | 3.383714 | 3.319716 | 3.663280 | 0.884966 | 0 |
| random | 1 | 0.001 | 3.918831 | 3.917506 | 4.322991 | 0.864403 | 0 |
| random | 1 | 0.01 | 3.317075 | 3.275012 | 3.613983 | 0.885076 | 0 |
| random | 1 | 0.1 | 3.429899 | 3.357082 | 3.704563 | 0.885114 | 0 |
| random | 2 | 0.001 | 3.757443 | 3.755317 | 4.143896 | 0.869504 | 0 |
| random | 2 | 0.01 | 3.311852 | 3.258109 | 3.595302 | 0.885845 | 0 |
| random | 2 | 0.1 | 3.437663 | 3.372147 | 3.721157 | 0.884320 | 0 |

Lowest best-state macro total loss: zero-seed0-lr0.1, total 3.57965878, primary 3.24402178, tightness 0.88419871.

The bounded LP reference has primary MSE 3.10548996, total loss 3.42667655, and tightness 0.890782813. It maximizes mean heuristic, whereas this diagnostic minimizes combined regression loss. Differences in MSE or tightness are not by themselves proof of an optimization or constraint error.

Total runtime including file verification and plotting: 59.031 seconds. Optimization/diagnostics wall time summed over ten problems: 51.743 seconds. Conditions within a problem run together; per-condition timings in the detailed CSV are explicitly amortized, not independently measured timings.

Protected-file verification: 8434 files checked; unchanged=True. Manifests before/after and a changed/deleted/added list are saved. Coverage includes original dataset, configs, source/oracles, deployment copies, existing local checkpoints and the local KEV checkout (excluding version-control/virtual-environment/cache directories). No existing pipeline file is written by this script.

Artifacts: summary.json, aggregate_results.csv, per_problem_results.csv, per_state_predictions.csv, convergence_curves.csv, per_problem_curves.csv, convergence.png/pdf, diagnostics.png/pdf, and logits/*.npz. NPZ files contain only this standalone experiment's best/final logit arrays and ordered trial metadata, not KEV checkpoints.

Reproduce in a fresh output directory:

```bash
.venv-oracle/bin/python direct_logit_optimization.py --output potential-runs/direct-logit-reproduction
```

No changes or integration into the existing training pipeline are proposed by this experiment.
