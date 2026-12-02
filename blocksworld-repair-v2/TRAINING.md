# Blocksworld repair v2 deployment and future four GPU training

The release contains 1,200 training problems and 150 problems in each validation/test split. Each size 3, 4, 5, 6, 8 and 10 contributes 200/25/25 problems. The 500 new problems have exactly 50 unique exact-labeled states each. Original v1 split bytes and record versions are preserved; new records carry version 2.0.0. `small/` is the legacy directory name for the combined splits, including 8/10 blocks.

The current 3–6 block pilot must continue in its existing directory. This package uses a separate deployment directory and does not overwrite that pilot's source, dataset, configuration or checkpoints. No actual KEV training was run during dataset preparation.

## Transfer without affecting the running pilot

From the local repository:

```bash
rsync -avP deployment/kev-potential-v2-h100.tar.gz USER@H100_HOST:~/kev-potential-v2-h100.tar.gz
```

On the H100 server:

```bash
mkdir -p ~/kev-potential-v2
tar -xzf ~/kev-potential-v2-h100.tar.gz -C ~/kev-potential-v2
cd ~/kev-potential-v2
sha256sum -c SHA256SUMS.v2-h100
```

Continue using the existing working KEV Python environment, for example `~/kev/.venv/bin/python`. The runtime requires that environment's CUDA PyTorch, Transformers, PEFT and KEV installation. It does not require Fast Downward, SciPy, NetworkX or pretrained weights in this transfer package. Those are needed only to regenerate/audit solver provenance locally, not to train on the verified public labels.

## Prepare configs only

This command reads the original pretrained checkpoint path from the existing integration config. It does not load KEV or start training:

```bash
cd ~/kev-potential-v2
~/kev/.venv/bin/python -m experiments.prepare_v2_training \
  --reference-config ../kev-potential-integration/configs/potential/integration.yaml
```

Alternatively pass `--init-from /absolute/path/to/local/kev/checkpoint`. The two new `*-server.yaml` files are created without overwriting templates or original pilot configs. The full run starts from the selected initialization with a fresh optimizer; it does not automatically resume the v1 pilot or overfit run.

## After the pilot finishes and all four H100s are free

The following commands are prepared for future execution. They were not executed during local dataset generation.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_v2_distributed.py \
  --config configs/potential/smoke-v2-4gpu-server.yaml --smoke
```

This is the real GPU smoke test: there is no `--mock`. Each process uses its own H100 and its own model replica, and synchronized trainable gradients produce one update. The smoke seed deliberately includes both 8- and 10-block problems. Require finite positive LoRA/head gradient norms, intended parameter updates, identical replicas, zero empirical violations, and `acceptance_passed=true`. Inspect per-GPU peak memory. No model checkpoint is written by the smoke test.

The completed LOCAL compatibility test used four CPU processes with `--mock --smoke`; its output is `four_process_mock_smoke.json`. It verifies data loading, gradient reduction and replica agreement, not actual KEV kernels, BF16 behavior, token admission, H100 memory fit or throughput. Larger problems have 81/121 score questions. Four model replicas do not pool GPU memory; real memory fit remains unverified. `max_state=4096` is an admission budget and does not establish memory fit.

Only after the real smoke test succeeds, launch the prepared full run in tmux:

```bash
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_v2_distributed.py \
  --config configs/potential/full-v2-4gpu-server.yaml
```

Settings: 1,200 training problems, all 150 validation problems after each epoch, ten epochs maximum, early stopping after three non-improving validation epochs, LR 2e-5, global batch eight (two problems per GPU/update), 150 updates/epoch, BF16 backbone and FP64 constraints, gradient checkpointing, no W&B by default. Output: `potential-runs/full-v2-4gpu`. The test split is rejected by the training loader.

Resume only a matching v2 distributed run with the same world size/configuration:

```bash
~/kev/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_potential_v2_distributed.py \
  --config configs/potential/full-v2-4gpu-server.yaml \
  --resume potential-runs/full-v2-4gpu/last
```

## Separation from the v1 pipeline

`planning_dataset/potential_v2_data.py` is a new, opt-in loader. The original v1 loader remains unchanged and rejects the new versions, counts and FD label methods. `train_potential_v2_distributed.py` loads a private instance of the existing distributed implementation and supplies only this new data loader. The original model, pointer-head expectation, LoRA loading, constraint layer, loss and distributed optimization code are reused unchanged. Importing the new adapter does not change the original trainer's loader or an already-running process.

Only verified exact cost labels are public. Oracle coefficients, proof traces and repair-distance metadata are not training features or supervision. The bounded oracle maximizes mean raw heuristic, then evaluates clipped h; its reported tightness is a reference, not a global clipped-objective certificate.

## Reproduce generation and audit on CPU

From the development repository with its existing CPU environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-oracle/bin/python -m experiments.blocksworld_repair_v2
.venv-oracle/bin/python -W ignore -m experiments.audit_blocksworld_repair_v2
.venv-oracle/bin/python -m experiments.report_blocksworld_repair_v2
```

Default generation uses eight RAM-limited CPU workers, a 300-second wall timeout, a 2-GiB per-solver limit and Fast Downward `astar(lmcut())`. Use `--fd` for another existing Fast Downward installation. The 20-problem pilot is reused; a passing pilot automatically continues to 500 problems. Repeating the command on this complete release verifies the hashes and performs zero new solver calls. Incomplete runs resume committed tasks and the SQLite exact suffix cache. `--pilot-only` stops after the initial pilot. Unresolved attempts are separate and are never promoted to exact labels.

Complete local provenance remains in `records/`, `solver_runs/`, `solver_calls.jsonl`, `progress/` and `cache.sqlite`. The lightweight H100 package excludes raw search logs, solver cache and internal proof records; those are not needed by training. `summary.html`, release/validation/audit reports and the protected-source hash checks are included in the package. Original existing pipeline/data files remained unchanged throughout generation.
