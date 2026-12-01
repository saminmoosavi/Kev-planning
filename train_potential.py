#!/usr/bin/env python3
"""Single GPU problem-level trainer. No classification loss or calibration."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time
import torch
from planning_dataset.potential_training import (load_split, balanced_subset, MockPotentialModel,
    KevPotentialModel, evaluate_problem, save_checkpoint, restore_checkpoint, synchronize)


def mean_stats(rows):
    # Losses and errors are macro means: each problem has equal influence.
    counts = {'admissibility_violations', 'consistency_violations', 'goal_state_violations', 'consistency_edges'}
    return {k: (sum(r[k] for r in rows) if k in counts else (sum(r[k] for r in rows if r[k] is not None) / sum(r[k] is not None for r in rows)
                if any(r[k] is not None for r in rows) else None)) for k in rows[0]}


def run(config, mock=False, resume=None):
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Initial implementation supports one process; distributed reduction is not implemented')
    if config['mode'] != 'lora': raise ValueError('Only continued LoRA training is supported')
    t = config['train']
    if min(t['batch'], t['accum'], t['epochs']) < 1: raise ValueError('Positive batch/accum/epochs required')
    torch.manual_seed(t.get('seed', 0))
    random.seed(t.get('seed', 0))
    device = 'cpu' if mock else 'cuda'
    if not mock and not torch.cuda.is_available(): raise RuntimeError('Actual KEV requires CUDA; use --mock locally')
    train = load_split(config['data'], 'train')
    validation = load_split(config['data'], 'validation')
    if {p.record['problem_id'] for p in train} & {p.record['problem_id'] for p in validation}:
        raise ValueError('Train/validation overlap')
    train = balanced_subset(train, config.get('train_problems', 800))
    # Mock CLI smoke runs may explicitly reduce validation; actual runs always use all 100.
    if mock: validation = validation[:config.get('mock_validation_problems', 2)]
    model = MockPotentialModel() if mock else KevPotentialModel(config['init_from'], device, t['checkpointing'])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t['lr'], weight_decay=t['weight_decay'])
    group_size = t['batch'] * t['accum']
    steps = math.ceil(len(train)/group_size) * t['epochs']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t['lr'], total_steps=steps, pct_start=.2 if steps == 10 else .1)
    out = Path(config['output'])
    out.mkdir(parents=True, exist_ok=True)
    progress = dict(epoch=0, step=0, best=float('inf'), bad_epochs=0)
    if resume:
        saved = restore_checkpoint(resume, model, opt, sched)
        # Scheduler and data selection must keep their original interpretation.
        if saved['config'] != config: raise ValueError('Resume requires identical configuration')
        progress = saved['progress']
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    (out / 'training_problem_ids.json').write_text(json.dumps([p.record['problem_id'] for p in train], indent=2))
    wb = None
    if config.get('wandb', {}).get('enabled'):
        import wandb
        wb = wandb.init(project=config['wandb'].get('project', 'kev-potentials'), config=config)

    def log(row):
        print(json.dumps(row), flush=True)
        with (out / 'metrics.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
        if wb: wb.log(row)

    if config.get('experiment') == 'baseline':
        model.eval()
        with torch.no_grad():
            rows = [evaluate_problem(model, p, t['auxiliary_loss_weight'])[1] for p in validation]
        log(dict(phase='pretrained_validation', gpu_peak_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else 0, **mean_stats(rows)))
        return
    initial_overfit = None
    if config.get('experiment') == 'overfit':
        model.eval()
        with torch.no_grad():
            initial_overfit = mean_stats([evaluate_problem(model, p, t['auxiliary_loss_weight'])[1] for p in train])
        log(dict(phase='overfit_initial', **initial_overfit))
    for epoch in range(progress['epoch'], t['epochs']):
        model.train()
        order = list(train)
        random.Random(t.get('seed', 0) + epoch).shuffle(order)
        for offset in range(0, len(order), group_size):
            group = order[offset:offset+group_size]
            opt.zero_grad(set_to_none=True)
            rows = []
            synchronize(device)
            started = time.perf_counter()
            if device == 'cuda': torch.cuda.reset_peak_memory_stats()
            for p in group:
                loss, stats = evaluate_problem(model, p, t['auxiliary_loss_weight'])
                (loss / len(group)).backward()
                rows.append(stats)
            norm = torch.nn.utils.clip_grad_norm_(params, t['gradient_clip'], error_if_nonfinite=True)
            opt.step()
            sched.step()
            synchronize(device)
            progress['step'] += 1
            log(dict(phase='train', epoch=epoch+1, step=progress['step'], gradient_norm=float(norm),
                     lr=opt.param_groups[0]['lr'], seconds_per_problem=(time.perf_counter()-started)/len(group),
                     gpu_peak_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else 0, **mean_stats(rows)))
        model.eval()
        with torch.no_grad():
            rows = [evaluate_problem(model, p, t['auxiliary_loss_weight'])[1] for p in validation]
        stats = mean_stats(rows)
        log(dict(phase='validation', epoch=epoch+1, **stats))
        progress['epoch'] = epoch+1
        improved = stats['total_loss'] < progress['best'] - t.get('min_delta', 0.)
        if improved:
            progress.update(best=stats['total_loss'], bad_epochs=0)
            save_checkpoint(out/'best', model, opt, sched, dict(progress), config)
        else: progress['bad_epochs'] += 1
        save_checkpoint(out/'last', model, opt, sched, dict(progress), config)
        if progress['bad_epochs'] >= t.get('patience', 3): break
    if initial_overfit is not None:
        model.eval()
        with torch.no_grad():
            final = mean_stats([evaluate_problem(model, p, t['auxiliary_loss_weight'])[1] for p in train])
        reduced = final['primary_loss'] < initial_overfit['primary_loss']
        log(dict(phase='overfit_final', prediction_error_reduced=reduced, **final))
        if not reduced: raise RuntimeError('Overfit check failed: cost-to-go MSE did not decrease')
    if wb: wb.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--resume')
    a = ap.parse_args()
    # JSON is a YAML subset; supplied configs work locally without PyYAML.
    text = Path(a.config).read_text()
    try: config = json.loads(text)
    except json.JSONDecodeError:
        import yaml
        config = yaml.safe_load(text)
    run(config, a.mock, a.resume)

if __name__ == '__main__': main()
