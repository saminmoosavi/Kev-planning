#!/usr/bin/env python3
"""Inference-only evaluation of the original, held-out scalability release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from planning_dataset import blocks
from planning_dataset.potential_training import Problem, features, evaluate_problem, synchronize
from train_potential import mean_stats


def load_problems(root, sizes):
    path = root / 'large_evaluation/evaluation.jsonl'
    manifest = json.loads((root / 'release_manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['public_data_sha256']['large_evaluation/evaluation.jsonl']:
        raise ValueError('Large evaluation checksum mismatch')
    result = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if len(r['objects']) not in sizes:
            continue
        if r['dataset_version'] != '1.0.0' or r['split'] != 'evaluation_only' or r['training_eligible']:
            raise ValueError('Expected held-out v1 evaluation record')
        ps = tuple(r['grounded_predicates'])
        expected = set().union(*(a.pre | a.add | a.delete for a in blocks.actions(r['objects'])))
        if set(ps) != expected or len(set(ps)) != len(ps):
            raise ValueError('Predicate universe mismatch')
        samples = r['sampled_states']
        if not samples or any(s['label_method'] not in ('fd', 'optimal-plan-suffix') for s in samples):
            raise ValueError('Require exact solver or optimal suffix labels')
        states = [frozenset(s['predicates']) for s in samples]
        labels = torch.tensor([s['optimal_cost_to_go'] for s in samples], dtype=torch.float64)
        if not torch.isfinite(labels).all() or (labels < 0).any() or (labels != labels.round()).any():
            raise ValueError('Invalid exact labels')
        if any(not blocks.valid(s, r['objects']) for s in states):
            raise ValueError('Invalid state')
        if any((v == 0) != (set(r['goal_predicates']) <= s) for s, v in zip(states, labels.tolist())):
            raise ValueError('Goal label mismatch')
        features(states, ps)
        result.append(Problem(r, ps, states, labels))
    if not result or len({p.record['problem_id'] for p in result}) != len(result):
        raise ValueError('Empty evaluation or duplicate problems')
    if set(len(p.record['objects']) for p in result) != set(sizes):
        raise ValueError('Requested block size missing')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', default='blocksworld-repair-v1')
    ap.add_argument('--blocks', nargs='+', type=int, default=[10, 12, 15, 17])
    ap.add_argument('--output', required=True)
    ap.add_argument('--predicate-chunk-size', type=int, default=4)
    ap.add_argument('--max-state', type=int, default=8192)
    ap.add_argument('--validate-only', action='store_true')
    args = ap.parse_args()
    problems = load_problems(Path(args.data), args.blocks)
    print(json.dumps({'phase': 'dataset_verified', 'problems': len(problems),
                      'states_by_blocks': {str(n): sum(len(p.states) for p in problems if len(p.record['objects']) == n) for n in args.blocks}}), flush=True)
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Actual KEV evaluation requires CUDA')
    output = Path(args.output)
    if output.exists():
        raise ValueError('Use a new output directory to preserve previous results')
    saved = torch.load(Path(args.checkpoint) / 'training.pt', map_location='cpu', weights_only=False)
    config = saved['config']
    os.environ['KEV_PREDICATE_CHUNK_SIZE'] = str(args.predicate_chunk_size)
    from planning_dataset.chunked_potential import ChunkedKevPotentialModel
    model = ChunkedKevPotentialModel(config['init_from'], 'cuda', False, max_state=args.max_state)
    missing, unexpected = model.load_state_dict(saved['model'], strict=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    if unexpected or trainable.intersection(missing):
        raise ValueError('Checkpoint does not cover expected parameters')
    epoch = saved['progress']['epoch']
    del saved
    model.eval()
    output.mkdir(parents=True)
    rows, per_size = [], {n: [] for n in args.blocks}
    synchronize('cuda')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for i, p in enumerate(problems, 1):
            _, stats = evaluate_problem(model, p, config['train']['auxiliary_loss_weight'])
            rows.append(stats)
            n = len(p.record['objects'])
            per_size[n].append(stats)
            row = dict(problem_id=p.record['problem_id'], blocks=n, evaluated_states=len(p.states), **stats)
            with (output / 'per_problem_metrics.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(dict(completed=i, total=len(problems), **row)), flush=True)
            model.encodings.clear()
            model._chunk_encodings.clear()
    synchronize('cuda')
    summary = dict(checkpoint=args.checkpoint, checkpoint_epoch=epoch,
                   evaluation_split='evaluation_only', evaluation_problems=len(problems),
                   evaluated_states=sum(len(p.states) for p in problems),
                   evaluation_seconds=time.perf_counter()-started,
                   gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                   predicate_chunk_size=args.predicate_chunk_size, max_state=args.max_state,
                   aggregate=mean_stats(rows), by_blocks={str(n): mean_stats(a) for n, a in per_size.items()})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
