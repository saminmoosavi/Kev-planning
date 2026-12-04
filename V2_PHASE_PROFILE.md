# Diagnose v2 training time before full training

The measured chunk-4 step took 756.05 seconds and chunk-16 took 808.69 seconds. The latter used roughly 20.87 GiB peak allocated GPU memory. Its macro mean predicate-weight generation time dropped from 132.92 to 105.43 seconds/problem, while synchronized step time increased. Macro forward times cannot identify the slowest rank or distinguish backward/recomputation from communication waits. A larger chunk has not established a speedup.

This separate diagnostic repeats the exact eight smoke-test problems, on their original rank assignments, for two updates in one process lifetime. First-use work and the subsequent step are reported separately. It reuses the chunked model, v2 data, unchanged constraint/loss, global loss scaling and gradient-reduction implementation. It performs no validation, writes no model checkpoint, and does not modify YAML files or existing trainers. Diagnostic updates are discarded at exit. No KEV weights or GPUs were used in local verification.

Every rank logs model readiness; problem forward start/end; backward start/end; periodic question-chunk entries (including recomputation); waiting for other ranks; and step completion. Each step reports:

- Per-problem forward time, including the existing empirical checks, plus weight-generation/constraint subtimes.
- Per-problem backward wall time, synchronized with that GPU.
- An explicit arrival barrier measuring imbalance/waiting before gradient reduction.
- Gradient reduction time measured after all ranks have arrived.
- Gradient-check overhead separately from optimizer/clipping time.
- Peak allocated/reserved memory and replica equality.

The added barrier redistributes waiting into a named measurement; it does not change the mathematical update. Logging and barriers add some profiling overhead. Timings should diagnose the dominant cost, not be treated as a perfect production benchmark. All metrics use the original problem-level loss scaling. Two updates use the same AdamW/OneCycle starting schedule and disabled weight decay as the smoke test.

## Transfer

```bash
# Local machine
rsync -avP deployment/v2-phase-profile.tar.gz USER@H100_HOST:~/v2-phase-profile.tar.gz

# Server: new diagnostic files only
cd ~/kev-potential-v2
tar -xzf ~/v2-phase-profile.tar.gz
sha256sum -c SHA256SUMS.v2-phase-profile
```

Use only when no old run is using the selected GPUs. This requires the previously installed memory update (`planning_dataset/chunked_potential.py`). No extra Python dependencies are needed beyond the working KEV environment.

```bash
cd ~/kev-potential-v2
export CUDA_VISIBLE_DEVICES=0,1,2,3
export KEV_PREDICATE_CHUNK_SIZE=16
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
set -o pipefail
/data1/samin/kev/.venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 profile_v2_training.py \
  --config configs/potential/smoke-v2-4gpu-server.yaml \
  --steps 2 --output potential-runs/v2-profile-chunk16 \
  2>&1 | tee v2-profile-chunk16.log
```

If the observed slow rate persists, two updates may take roughly 27 minutes plus loading. Use `--steps 1` for phase breakdown only, but that will not distinguish first-use from warmed execution. Progress messages appear throughout; do not launch simultaneous copies. Choose a fresh output directory for separate comparisons because per-rank JSONL logs append.

Results: `potential-runs/v2-profile-chunk16/profile.json` plus rank-0..3.jsonl. `profile.json` is updated after each global update; it contains each rank's timings, problem IDs, predicate counts in progress logs, gradients and memory. Share `profile.json` to diagnose next steps. Real per-GPU peak memory and speed remain server measurements. Do not start full training until throughput is understood.

The local four-process CPU mock completed two updates, maintained equal replicas and wrote no training checkpoint. That verifies control flow and timing collection, not H100 speed or kernel behavior. The CPU command used `--mock` and the supplied local v2 smoke config; omit `--mock` for the server diagnostic.
