# V2 predicate question activation memory update

The unchunked KEV training forward evaluates every question row together: up to 121 for a ten-block problem. Four-GPU replication does not spread one problem's activations across devices. This separate entry point limits question rows per forward and applies whole-chunk activation checkpointing. It targets forward/backward memory, not OOM during model loading or competition with other GPU jobs.

No original trainer, KEV model source, dataset, config, constraint layer, loss or existing checkpoint is modified. New files are `planning_dataset/chunked_potential.py` and `train_potential_v2_chunked.py`. The original v2 entry point remains available. The model has the same parameters and state keys, and remains a subclass of the original wrapper for checkpoint export.

The wrapper splits the existing strict encoding at question boundaries, preserving the complete PDDL/predicate prefix, question ordering, token positions, delimiters and option pointers. It concatenates differentiable pointer logits from every chunk before the original FP32 softmax/FP64 signed expectation. Constraint normalization and the loss still see the entire weight vector once. No questions or states are dropped, no probabilities are detached, and no inference APIs are used.

Non-reentrant whole-chunk checkpointing saves a CPU/CUDA RNG snapshot, including LoRA dropout, and recomputes each chunk during backward. A device marker ensures the correct GPU RNG is captured. Each closure binds its own encoding to avoid replaying the final loop chunk. Original layer checkpointing remains enabled. This trades extra computation for reduced saved activations. Dropout draws may differ from an unchunked batch because tensor shapes change; gradients are verified against a reference using the same chunk schedule.

## Transfer

```bash
# Local machine
rsync -avP deployment/v2-memory-update.tar.gz USER@H100_HOST:~/v2-memory-update.tar.gz

# H100 server, in the existing separate v2 directory
cd ~/kev-potential-v2
tar -xzf ~/v2-memory-update.tar.gz
sha256sum -c SHA256SUMS.v2-memory-update
```

The delta contains only new source/tests/documentation and CPU test results. It does not overwrite original trainers, configuration files, data or checkpoints. Do not launch on all four GPUs while the original pilot still occupies one of them; leave that pilot uninterrupted and wait for its GPUs to be free.

## Retry only the smoke test

Use the same working KEV interpreter and existing server config. No config edit is needed:

```bash
cd ~/kev-potential-v2
export CUDA_VISIBLE_DEVICES=0,1,2,3
export KEV_PREDICATE_CHUNK_SIZE=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
set -o pipefail
/data1/samin/kev/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 train_potential_v2_chunked.py \
  --config configs/potential/smoke-v2-4gpu-server.yaml --smoke \
  2>&1 | tee smoke-v2-chunked.log
```

Inspect `potential-runs/v2-four-gpu-smoke/distributed-smoke.json`. Require actual GPU execution (`mock=false`), finite nonzero LoRA/head gradients, updates in both parameter groups, identical replicas, zero empirical violations, and `acceptance_passed=true`. Actual H100 peak memory and runtime remain unverified locally. If activation memory still exceeds the device, retry chunk size one. If loading itself fails or other processes occupy memory, this change does not solve that cause; inspect `nvidia-smi` and the first traceback. Do not terminate unrelated GPU processes.

Only after the smoke test succeeds, future full training uses the same new entry point and retained chunk size:

```bash
/data1/samin/kev/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 train_potential_v2_chunked.py \
  --config configs/potential/full-v2-4gpu-server.yaml
```

The global problem batch remains eight; predicate chunk size is a separate setting. Execution metadata is added to the in-memory run config so distributed resume can reject a changed chunk/RNG schedule. Nothing is written into the input YAML. Resume a matching chunked run using `--resume potential-runs/full-v2-4gpu/last`; existing non-chunked runs are not silently treated as exact resumes.

## Local verification

Five CPU tests pass: encoding/pointer preservation, full loss/gradient/AdamW update equivalence without dropout, dropout checkpoint RNG/gradient equivalence, reduced saved activation references, and unchanged state keys/differentiable wrapper behavior. These use lightweight fake pointer models, not actual KEV. No pretrained weights or GPU training were loaded locally.

```bash
.venv-oracle/bin/python -m unittest discover -s tests -p test_chunked_potential.py -v
```

PyTorch documents the recomputation and RNG behavior at https://docs.pytorch.org/docs/2.8/checkpoint.html.
