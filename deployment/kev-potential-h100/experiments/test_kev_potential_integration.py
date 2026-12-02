#!/usr/bin/env python3
"""Experiment A: actual checkpoint, one problem, backward and optimizer update.

Run from repository root: python -m experiments.test_kev_potential_integration --config ...
No mocks or inference APIs in this test. Requires the H100 environment.
"""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from planning_dataset.potential_training import KevPotentialModel, load_split, evaluate_problem, synchronize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    text = Path(args.config).read_text()
    try: c = json.loads(text)
    except json.JSONDecodeError:
        import yaml
        c = yaml.safe_load(text)
    assert torch.cuda.is_available(), 'Run on the H100 server'
    torch.manual_seed(c['train'].get('seed', 0))
    model = KevPotentialModel(c['init_from'], 'cuda', c['train']['checkpointing'], max_state=c['train'].get('max_state', 2048)).train()
    problem = load_split(c['data'], 'train')[0]
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert any('lora_' in n for n in named), 'No trainable LoRA'
    assert any('head.' in n for n in named), 'No trainable pointer head'
    assert all('lora_' in n or 'head.' in n or 'trainable_tokens' in n for n in named), 'Unexpected unfrozen parameters'
    before = {n: p.detach().cpu().clone() for n, p in named.items()}
    opt = torch.optim.AdamW(named.values(), lr=c['train']['lr'], weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    synchronize('cuda')
    start = time.perf_counter()
    loss, stats = evaluate_problem(model, problem, c['train']['auxiliary_loss_weight'])
    assert torch.isfinite(loss)
    synchronize('cuda')
    forward = time.perf_counter()-start
    start = time.perf_counter()
    loss.backward()
    synchronize('cuda')
    backward = time.perf_counter()-start
    group_norms = {}
    for group in ('lora_', 'head.'):
        grads = [p.grad for n, p in named.items() if group in n and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        group_norms[group] = math.sqrt(sum(g.double().square().sum().item() for g in grads))
        assert math.isfinite(group_norms[group]) and group_norms[group] > 0, f'Invalid {group} gradients'
    norm = torch.nn.utils.clip_grad_norm_(named.values(), c['train']['gradient_clip'], error_if_nonfinite=True)
    opt.step()
    changed = [n for n, p in named.items() if not torch.equal(before[n], p.detach().cpu())]
    assert any('lora_' in n for n in changed) and any('head.' in n for n in changed)
    assert all(stats[k] == 0 for k in ('admissibility_violations', 'consistency_violations', 'goal_state_violations')), 'Empirical constraint violation'
    assert math.isfinite(forward) and forward > 0 and math.isfinite(backward) and backward > 0
    result = dict(stats, gradient_norm=float(norm), gradient_group_norms=group_norms,
                  lora_updated_parameters=sum('lora_' in n for n in changed),
                  head_updated_parameters=sum('head.' in n for n in changed), changed_parameters=changed,
                  forward_seconds=forward, backward_seconds=backward,
                  gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                  problem_id=problem.record['problem_id'], predicates=len(problem.predicates),
                  sampled_states=len(problem.states), acceptance_passed=True, gpu=torch.cuda.get_device_name())
    path = Path(c['output'])
    path.mkdir(parents=True, exist_ok=True)
    (path/'integration.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
