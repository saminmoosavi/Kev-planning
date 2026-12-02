# KEV predicate potential fine tuning

This implementation learns one signed predicate weight vector per PDDL problem, then shares it across the problem's sampled states. Local verification uses a small PyTorch model without KEV imports or pretrained downloads. Actual KEV experiments are prepared for one H100 and have not been executed.

## Implementation and architecture

`planning_dataset/potential_training.py` contains the release loader, ordered features, KEV wrapper, mock model, combined loss, empirical checks and checkpoint functions. `train_potential.py` owns optimization, accumulation, validation, best checkpoint selection and early stopping. `finetune_potential_local.py` provides the separate configuration entry point. Original KEV files, `finetune_local.py`, the dataset, constraints and oracle implementations are unchanged.

The implementation was based on the local `/home/samin/kev/kev/{model,checkpoint,train,data,api}.py` modules and the friend's launcher. KEV's `PointerHead` computes scaled dot products of projected decision and option hidden states. `DecisionModel.forward()` returns their differentiable logits; `probs()` is decorated with `torch.no_grad()` and is excluded. One question per predicate is constructed directly in KEV's internal record format. Its placeholder `label=0` only satisfies the encoder's record schema and is never consumed by a classification loss. No oracle weights are read.

The signed weight is the expected value of the ordered score levels `[-8,-4,-2,-1,0,1,2,4,8]` under a softmax of raw pointer logits. This preserves the backbone, adapters and head without adding parameters. Level descriptions express weights; the model never generates numeric text. This bounds pre-normalization weights to [-8,8], an initial modeling choice that may restrict expressiveness. Softmax saturation may also limit gradients. These are learning limitations, not changes to admissibility constraints.

The loader constructs `DecisionModel` with BF16 backbone and FP32 pointer head, then uses `PeftModel.from_pretrained(..., is_trainable=True)` with the checkpoint's actual adapter configuration. This preserves adapter rank, targets, alpha, dropout and any trainable token embeddings. KEV's serving loader defaults to frozen adapters and possible merging, so it is deliberately bypassed. Backbone parameters remain frozen; adapters and head train. Non-reentrant gradient checkpointing matches KEV training. Temperature remains 1 during both training and evaluation; original classification calibration is bypassed.

The expected weight tensor is cast to FP64 through differentiable PyTorch operations. The existing `blocksworld_layer` compiles grounded actions and sound mutex groups, normalizes weights, computes the conservative goal bound and evaluates raw and clipped heuristics. Its mathematics is unchanged. Training and inference do not enumerate reachable states. Empirical consistency checks apply each applicable action once to sampled states, using the same weight vector. Exhaustive enumeration appears only in the small independent unit test.

Each problem's loss is the mean squared clipped error plus 0.1 times the mean squared raw error over non-goals. With no non-goals, the auxiliary loss is graph-connected zero. Optimization averages problem losses equally, including the final incomplete accumulation group. `batch * accum` is the effective problem count per update; problems run sequentially to support ragged predicate counts and reduce memory. `batch` does not allocate a padded simultaneous model batch.

AdamW, gradient clipping, and OneCycleLR follow the compatible original trainer infrastructure. The launcher's special handling of exactly ten scheduler steps is preserved. The requested starting values are in the supplied configurations. Overfit uses 100 epochs, accumulation 1 and patience 100 to allow memorization; its final check requires lower training cost-to-go MSE. All other training defaults use ten epochs and patience three. For pilot/full, best selection minimizes validation total loss and last is saved every completed epoch. Overfit evaluates its selected ten training problems every five epochs and at completion, saving best/last only every ten epochs and at completion; best is selected among saved epochs. For all runs, resume restarts at the next epoch, with optimizer, scheduler, CPU/CUDA RNG and selection progress restored. Mid-epoch resume is not implemented. Pilot/full resume requires an identical configuration. Overfit resume also permits changes to accumulation, evaluation/checkpoint cadence and output directory, while retaining the same model, objective, subset and epoch target. For this migration, optimizer moments and completed epochs are restored, the learning-rate schedule is rebuilt for remaining updates, and selection metrics are reset.

`best/` and `last/` contain a KEV adapter, `head.pt`, tokenizer and `training.pt`. The latter includes trainable tensors and optimizer state; the frozen base is not copied. Resume uses `training.pt`; initialization can also point to a saved best adapter. Checkpoints must be loaded only from trusted sources. `best` is the selected model; the in-memory model after training is the last model.

## Dataset and evaluation

Only the verified release's `small/train.jsonl` and `small/validation.jsonl` are accessible through the loader. It checks release hashes, counts (800 and 100), IDs, split and eligibility metadata, exact `reverse-bfs` provenance, finite nonnegative integer labels, legal states, goals and predicate universes. Validation is correctly marked `training_eligible=false`; it is only evaluated. State features and score questions both use the stored predicate list. A permutation test verifies equivalent heuristics after reordering all aligned inputs. Hash validation preserves the association of PDDL, predicates, states and labels without rerunning exact search during training.

Subsets are deterministic round robin across (block count, complete versus partial stored goal), with IDs sorted inside each stratum. This gives equal representation where strata have enough records; exhausted strata contribute all their available records. Subset IDs are saved. No split is regenerated. Test and larger evaluation are rejected by the training loader and have no evaluation command here; add a separate final evaluation entry point after model selection.

Logs contain primary, auxiliary and total loss; MAE; RMSE; tightness; non-goal zero frequency; admissibility, consistency and goal violations; gradient norms; GPU peak allocated memory; learning rate; seconds per training problem; weight generation and constraint evaluation time. Tightness follows the existing oracle definition: mean h/h* over non-goals within each problem. Losses, MAE, per-problem RMSE, tightness, zero frequencies and timings are macro averages across problems; violation counts and checked consistency edges are summed. Thus logged RMSE is the mean of per-problem RMSEs, not pooled state RMSE. Tightness/zero frequency omit problems with no non-goals. GPU timing synchronizes CUDA. Constraint timing includes layer compilation and sampled-state feature construction. Training time includes checks, backward and optimization; separate integration forward time includes empirical checks. Integration also reports backward time and peak reserved GPU memory.

Empirical checks use tolerance 1e-7 and cover sampled states, sampled goal states and one-step successors. They complement the mathematical guarantee: action-level normalization bounds every legal transition, the relaxed goal bound lies below every legal goal potential, and nonnegative clipping preserves admissibility and consistency for positive costs. Floating point results still require tolerance. Conservative partial-goal bounds and linear potentials can make the best attainable heuristic weak; cost-to-go regression need not reach zero error even with successful optimization.

## Local verification

From the planning repository, with the existing CPU PyTorch environment:

```bash
.venv-oracle/bin/python -m unittest discover -s tests -p test_potential_training.py -v
.venv-oracle/bin/python -m unittest discover -s tests -p test_constraints.py -v
.venv-oracle/bin/python finetune_potential_local.py --config configs/potential/mock.yaml --mock
```

The configs are JSON-formatted YAML, so these commands do not require PyYAML. Normal YAML files are also accepted when PyYAML is installed. The mock CLI uses two balanced training problems and two validation problems for two epochs; this validation reduction is only allowed in mock mode. These outputs are pipeline smoke tests, not evidence of KEV learning quality.

See `potential-runs/local-verification.txt` for the initial report and `potential-runs/overfit-update-verification.txt` for the updated cadence/resume test report. Twelve potential-training tests and eight existing constraint tests passed on CPU PyTorch 2.15.0+cpu. New coverage includes all 900 train/validation records and ragged feature sizes; rejected timeout labels; ordering permutation; exact loss arithmetic; negative raw gradient recovery; graph-connected all-goal zero auxiliary; zero initialization; finite end-to-end gradients and updates; equal problem loss weighting and invariance to duplicating a problem's states; validation best selection, early stopping and trainer resume; optimizer/scheduler checkpoint round trip with identical next update; and exhaustive two/three-block checks across complete/partial goals and five random weight vectors. A fake KEV forward contract test confirms ordered score questions, strict encoding and gradient flow, without importing KEV. Actual checkpoint APIs are not verified by that test. An additional 30-step mock optimization check reduced the first training problem's primary MSE from 17.3333 to 15.5616; this only demonstrates mock optimization.

## Transfer to the server

Replace `USER@H100_HOST` below with your server login. Run on your local machine. The commands copy the existing KEV source and the required planning implementation/data, without weights, generated runs or unrelated datasets:

```bash
rsync -av --exclude '.git' --exclude '.venv*' --exclude 'runs' --exclude '__pycache__' /home/samin/kev/ USER@H100_HOST:~/kev/
rsync -av --relative planning_dataset tests configs/potential experiments/test_kev_potential_integration.py train_potential.py finetune_potential_local.py requirements-constraints.txt requirements-potential.txt POTENTIAL_TRAINING.md blocksworld-repair-v1/release_manifest.json blocksworld-repair-v1/small/train.jsonl blocksworld-repair-v1/small/validation.jsonl USER@H100_HOST:~/Kev-planning/
```

Run the second command from `~/Kev-planning`. The test and larger evaluation JSONL files need not be transferred for these experiments. The loader references only train/validation hashes in the release manifest.

## H100 environment and experiments

Use Python 3.12 or 3.13. Install the same KEV checkout examined locally; its `pyproject.toml` currently requires torch >=2.6,<2.9, transformers >=5.17,<6 and peft >=0.21, plus its other dependencies. The local mock environment's torch 2.15 CPU version is outside KEV's declared range and must not be copied as the server environment. Use the existing server CUDA PyTorch installation if it satisfies KEV's constraints, or install a CUDA wheel matching the server driver before installing KEV. Dependency resolution and hybrid-backbone kernels remain server checks.

```bash
cd ~/Kev-planning
python3.12 -m venv .venv-potential
source .venv-potential/bin/activate
python -m pip install -e ../kev -r requirements-potential.txt
# Optional when wandb.enabled is true:
python -m pip install wandb
```

The pretrained model is already on your server. Replace `init_from` in each config with the absolute path of its KEV checkpoint directory (containing `head.pt`, `adapter_config.json`, and adapter weights), or leave the Hub ID if it is already cached. The base and tokenizer referenced by checkpoint metadata must also be locally available/cached. For offline use:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
```

Run in order, from `~/Kev-planning` with the environment active:

```bash
# A: one actual KEV forward/backward/update; writes integration.json
python -m experiments.test_kev_potential_integration --config configs/potential/integration.yaml
# B: initial constrained baseline on the complete existing validation split
python finetune_potential_local.py --config configs/potential/baseline.yaml
# C: overfit ten deterministic balanced training problems; evaluate those same ten
python finetune_potential_local.py --config configs/potential/overfit.yaml
# D: 100 balanced training problems; evaluate all 100 validation problems
python finetune_potential_local.py --config configs/potential/pilot.yaml
# E: prepared full run; execute only after reviewing A through D
python finetune_potential_local.py --config configs/potential/full.yaml
# Resume an interrupted full run at its last completed epoch
python finetune_potential_local.py --config configs/potential/full.yaml --resume potential-runs/full/last
```

A asserts finite nonzero gradients separately in LoRA and head, checks that only intended parameter classes train, and verifies actual updates with weight decay disabled to prevent false success from decay alone. C raises an error if final training MSE fails to decrease. B, C and D never use test labels for selection. C evaluates only its ten training problems; B and D use the existing validation split. To evaluate the selected pilot adapter on validation, copy the baseline config to a new path, set `init_from` to `potential-runs/pilot/best` and give it a distinct output directory.

Inspect `metrics.jsonl`, `training_problem_ids.json`, `config.json`, `best/` and `last/` in each output directory. Use distinct output paths for new experiments; resuming appends logs.

## Remaining server checks and limits

Actual KEV loading, strict context fit, BF16/hybrid kernel execution, continued adapter training, GPU memory use, runtime, checkpoint export/reload, and learning improvements are unverified locally. The unchanged KEV training forward may repeat the PDDL prefix for every predicate question on hybrid backbones and retains all question graphs for a problem. One problem per microstep plus checkpointing reduces memory pressure but does not establish H100 fit. Experiment A measures only the first training problem; exercise representative six-block problems before the pilot if memory is close to the device limit. The wrapper sets train.max_state=2048 and uses KEV training_context to raise the row budget alongside it (max_branch=2688). Strict encoding raises on overflow rather than truncating the domain or dropping predicates. This explicitly overrides KEV’s default 384-token state limit, which is too small for the PDDL prompt.

The original trainer remains one GPU/process and rejects WORLD_SIZE greater than one. A separate four-GPU trainer is now available for pilot/full runs; see the next section. Four-process CPU tests pass, while actual H100/NCCL execution and speedup remain server checks. No actual KEV training was started locally.

## Resume the overfit experiment with reduced evaluation overhead

The original trainer evaluated all 100 validation problems after every epoch. The updated overfit workflow uses the same ten deterministic training problems for evaluation every five epochs (plus an initial comparison and completion). Accumulation is one, giving ten updates per epoch. Pilot/full retain validation evaluation and per-epoch checkpoint behavior.

Stop the old process before resuming. Resume starts after the last fully saved epoch; unsaved work must be repeated. Ensure `potential-runs/overfit/last/training.pt` exists. The helper below reads this trusted checkpoint without loading KEV and preserves its server-specific initialization/data paths. It refuses to overwrite an existing generated configuration. Old checkpoints are retained and new output goes to `potential-runs/overfit-fast`.

```bash
cd ~/kev-potential-integration
~/kev/.venv/bin/python -m experiments.prepare_overfit_resume \
  --checkpoint potential-runs/overfit/last
export CUDA_VISIBLE_DEVICES=0
~/kev/.venv/bin/python finetune_potential_local.py \
  --config configs/potential/overfit-resume.yaml \
  --resume potential-runs/overfit/last
```

The resumed optimizer retains its moments; OneCycleLR is intentionally replanned for the remaining updates because accumulation changed. Completed epochs and cumulative optimizer-step counts are retained. Validation-based best/patience statistics are reset because the evaluation population changed. The log prints `resume_migration` with the remaining update count. Config changes to the model, loss, seed, subset or training budget are rejected. Resume equivalence to uninterrupted training is not claimed when changing accumulation/scheduler.

`train_epoch` logs `training_seconds`; `overfit_evaluation` logs `evaluation_seconds` and `evaluation_problems=10`; `checkpoint` logs `checkpoint_seconds`. Overfit best/last are written at epochs divisible by ten and completion, including early termination. The final comparison reuses the final evaluation and marks it `reused_final_evaluation=true`. Best is selected only among checkpointed epochs, so an improvement at epoch five alone does not trigger a save.

Local mock tests verify the exact problem IDs, evaluation epochs 5/10/completion, checkpoint epochs 10/completion, ten optimizer updates per epoch, separate timing fields and migration from an old accumulation-eight checkpoint. Actual H100 resume remains to be verified on the server.

## Four GPU pilot and full training

`train_potential_distributed.py` is a separate torchrun entry point. The overfit trainer and its checkpoint/config files are unchanged. `planning_dataset/distributed_potential.py` implements explicit trainable-gradient synchronization using PyTorch distributed collectives. Each process sets its own CUDA device and uses NCCL; local mock tests use Gloo. These follow [PyTorch's distributed communication APIs](https://docs.pytorch.org/docs/2.8/distributed.html). There is no DDP or FSDP wrapper and no model sharding. Each H100 must hold a full frozen backbone plus its trainable adapter/head and activations.

The effective update batch remains `train.batch * train.accum`, globally across all ranks. With the supplied batch=1 and accum=8, every update contains eight distinct problems, two per GPU. Each problem loss is divided by the actual global group size; gradients are SUM-reduced exactly once per update before global-norm clipping and AdamW. Parameters unused everywhere keep grad=None so AdamW does not decay them. Only trainable tensors are communicated in bounded-size buckets. The frozen backbone, constraint mathematics, predicate ordering, expected-score readout and loss are unchanged. Each GPU still processes its assigned problems sequentially; parallelism is across GPUs rather than padded problem batching.

A single deterministic shuffled global problem order is partitioned by rank inside each update. Uneven final groups do not repeat or discard problems; idle ranks contribute zeros only for parameters used by another rank. All replicas take the same optimizer/scheduler steps. Consequently this preserves the same equal-problem objective and update count as single-GPU training. Rank-specific dropout randomness can make actual KEV trajectories differ from the single-GPU trajectory.

Validation is sharded without padding: four GPUs each evaluate 25 of the original 100 validation problems. Macro metrics and violation/edge counts retain the single-GPU definitions. Rank 0 alone logs and saves checkpoints. `gpu_memory_by_rank` reports each GPU separately; training-step/epoch and validation times use the slowest rank. No throughput guarantee or numeric H100 memory estimate has been established. Object collectives for small metrics/RNG records, synchronization, model-loading contention, checkpoint I/O and uneven problem lengths can limit speedup. Frozen base weights are not summed across devices to create pooled memory.

### Transfer and prepare

The incremental archive is `deployment/four-gpu-update.tar.gz`. It contains the new distributed trainer/helpers, context-compatible potential wrapper, four-GPU configs, config generator, tests, reports and this runbook. It excludes pretrained weights, datasets and saved training checkpoints. The existing deployment directory must already contain the initial source and train/validation data. Wait for the old overfit run to finish or stop it safely before launching work on all four GPUs; these launch commands need exclusive access to those devices.

```bash
# Local machine
cd /home/samin/Kev-planning
rsync -avP deployment/four-gpu-update.tar.gz USER@H100_HOST:~/four-gpu-update.tar.gz

# H100 server
cd ~/kev-potential-integration
tar -xzf ~/four-gpu-update.tar.gz
sha256sum -c SHA256SUMS.four-gpu-update
~/kev/.venv/bin/python -m experiments.prepare_four_gpu_configs
```

The generator reads the original pretrained checkpoint path from `configs/potential/integration.yaml` and preserves the pilot/full data and training settings. It creates new `*-server.yaml` files without overwriting source configs. To select another pretrained checkpoint, pass `--init-from /absolute/path/to/checkpoint`. If generated configs already exist, inspect them or explicitly use `--force` to regenerate. This does not read overfit weights or launch training. No additional Python dependencies beyond the working KEV PyTorch environment are needed; CUDA PyTorch must have NCCL support.

### Smoke test before training

```bash
cd ~/kev-potential-integration
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_distributed.py --config configs/potential/distributed-smoke-server.yaml --smoke
```

The smoke test performs exactly one global optimizer update with weight decay disabled and writes `potential-runs/distributed-smoke/distributed-smoke.json`. It saves no model checkpoint. Acceptance requires `acceptance_passed=true`, `world_size=4`, `replicas_equal=true`, finite positive LoRA and head gradient-group norms, positive update counts in both groups, and zero empirical constraint violations. It reports per-rank GPU memory and synchronized training-step time. The initial global batch is selected deterministically from the balanced pilot subset; it is not a comprehensive H100 memory stress test for every possible six-block problem.

### Measure actual speedup

The config generator also creates matched one-epoch benchmarks using the 100 pilot training and 100 validation problems with the same global update size and learning-rate schedule. Run them sequentially, outside any active training process:

```bash
CUDA_VISIBLE_DEVICES=0 ~/kev/.venv/bin/python finetune_potential_local.py \
  --config configs/potential/benchmark-1gpu-server.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 ~/kev/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 train_potential_distributed.py \
  --config configs/potential/benchmark-4gpu-server.yaml
```

Compare `train_epoch.training_seconds` in `potential-runs/benchmark-1gpu/metrics.jsonl` and `potential-runs/benchmark-4gpu/metrics.jsonl`: speedup is single-GPU time divided by four-GPU time. Compare `evaluation_seconds` separately, or divide the sums of training and evaluation times to estimate combined compute speedup. These exclude initialization and checkpoint I/O; include wall time if those matter for the run. First-epoch timing includes kernel warmup. Inspect per-rank memory and variation across a longer pilot before expecting a stable 2x gain.

### Pilot and full commands

Start the pilot from the original pretrained checkpoint, not the overfit checkpoint:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_distributed.py --config configs/potential/pilot-4gpu-server.yaml
```

Review validation against the pretrained baseline before full training. The prepared full command is:

```bash
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_distributed.py --config configs/potential/full-4gpu-server.yaml
```

New output paths are `potential-runs/pilot-4gpu` and `potential-runs/full-4gpu`. Existing overfit outputs are not touched. Only rank 0 writes `best/` and `last/`, every epoch as in the single-GPU pilot/full trainer. Each checkpoint includes `distributed.pt` holding rank-specific RNG states and world-size/config metadata in addition to the normal adapter/head/training files. Resume at an epoch boundary using the same configuration and four processes:

```bash
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_distributed.py --config configs/potential/pilot-4gpu-server.yaml \
  --resume potential-runs/pilot-4gpu/last
```

Existing single-GPU training.pt files are deliberately not accepted as distributed resume checkpoints. Changing world size/config also fails explicitly. To start a new run from a compatible adapter, use it as initialization, which starts a new optimizer/schedule rather than claiming exact resume. Each rank must see the same files. This initial implementation supports one host; multi-node operation and automatic recovery are not verified.

### Local distributed verification

`potential-runs/distributed-verification.txt` records two successful tests that launch four actual CPU processes, including multiple end-to-end runs. Coverage includes serial-reference gradient/update equivalence for groups of sizes 8, 5 and 1; ranks with no local problems; unused-parameter semantics; replica equality; duplicate-free partitioning; validation aggregation; rank-0 checkpointing; identical next-epoch model/scheduler/progress after distributed resume; and a one-update smoke run that creates no checkpoint. `potential-runs/distributed-single-gpu-regression.txt` records the unchanged twelve potential-training and eight constraint tests passing. Config-generation checks also verify preservation of server-specific pretrained paths. Local PyTorch is 2.15 CPU; the server's CUDA 2.8/NCCL and actual KEV remain unverified.

```bash
OMP_NUM_THREADS=1 .venv-oracle/bin/python -m unittest discover -s tests -p test_distributed_potential.py -v
```

Local process tests require permission to open loopback sockets. The restricted sandbox blocks them; verification was performed with local socket access outside that sandbox. No model weights were downloaded and no actual KEV training was run locally.
