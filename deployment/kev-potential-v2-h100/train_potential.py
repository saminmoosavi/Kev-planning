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


def overfit_resume_compatible(old, new):
    """Only execution cadence may change; model, objective and subset stay fixed."""
    import copy
    if old.get('experiment') != 'overfit' or new.get('experiment') != 'overfit':
        return False
    def normalized(c):
        c = copy.deepcopy(c)
        c.pop('output', None)
        t = c['train']
        for key in ('accum', 'eval_every_epochs', 'checkpoint_every_epochs', 'evaluation_split'):
            t.pop(key, None)
        t.setdefault('max_state', 2048)
        return c
    return normalized(old) == normalized(new)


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
    overfit = config.get('experiment') == 'overfit'
    train = balanced_subset(train, config.get('train_problems', 800))
    evaluation_split = t.get('evaluation_split', 'train' if overfit else 'validation')
    if not overfit and evaluation_split != 'validation':
        raise ValueError('Pilot/full evaluation must use the original validation split')
    if overfit and evaluation_split != 'train':
        raise ValueError('Overfit evaluation must use its selected training problems')
    validation = train if overfit else load_split(config['data'], 'validation')
    eval_every = t.get('eval_every_epochs', 5) if overfit else 1
    checkpoint_every = t.get('checkpoint_every_epochs', 10) if overfit else 1
    if min(eval_every, checkpoint_every) < 1:
        raise ValueError('Evaluation/checkpoint intervals must be positive')
    # Mock CLI smoke runs may explicitly reduce validation; actual runs always use all 100.
    if mock and not overfit: validation = validation[:config.get('mock_validation_problems', 2)]
    model = MockPotentialModel() if mock else KevPotentialModel(config['init_from'], device, t['checkpointing'], max_state=t.get('max_state', 2048))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t['lr'], weight_decay=t['weight_decay'])
    group_size = t['batch'] * t['accum']
    steps = math.ceil(len(train)/group_size) * t['epochs']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t['lr'], total_steps=steps, pct_start=.2 if steps == 10 else .1)
    out = Path(config['output'])
    out.mkdir(parents=True, exist_ok=True)
    progress = dict(epoch=0, step=0, best=float('inf'), bad_epochs=0)
    if resume:
        # Inspect compatibility before loading model/optimizer state.
        header = torch.load(Path(resume)/'training.pt', map_location='cpu', weights_only=False)
        changed = header['config'] != config
        if changed and not overfit_resume_compatible(header['config'], config):
            raise ValueError('Incompatible resume configuration: only overfit cadence/output changes are supported')
        saved = restore_checkpoint(resume, model, opt, None if changed else sched)
        progress = dict(saved['progress'])
        if changed:
            # Old accum=8 has a different number of updates. Preserve optimizer
            # moments, but build a new schedule for the remaining epochs.
            remaining = math.ceil(len(train)/group_size) * (t['epochs'] - progress['epoch'])
            if remaining <= 0:
                raise ValueError('Checkpoint already completed the configured epochs')
            for group in opt.param_groups:
                group['lr'] = t['lr']
                group.pop('initial_lr', None)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t['lr'], total_steps=remaining,
                                                        pct_start=.2 if remaining == 10 else .1)
            progress.update(best=float('inf'), bad_epochs=0, checkpoint_best=float('inf'))
            print(json.dumps(dict(phase='resume_migration', completed_epochs=progress['epoch'],
                                  preserved_optimizer_steps=progress['step'], remaining_optimizer_steps=remaining,
                                  optimizer_moments_preserved=True, scheduler_replanned=True,
                                  selection_metrics_reset=True)), flush=True)
        del header, saved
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
    def evaluate_timed(problems):
        model.eval()
        synchronize(device)
        started = time.perf_counter()
        with torch.no_grad():
            rows = [evaluate_problem(model, p, t['auxiliary_loss_weight'])[1] for p in problems]
        synchronize(device)
        return mean_stats(rows), time.perf_counter()-started

    initial_overfit = None
    if overfit:
        initial_overfit, elapsed = evaluate_timed(train)
        log(dict(phase='overfit_initial', evaluation_seconds=elapsed, evaluation_problems=len(train),
                 evaluation_split='train', **initial_overfit))
    final_stats = None
    final_eval_seconds = None
    for epoch in range(progress['epoch'], t['epochs']):
        model.train()
        synchronize(device)
        epoch_started = time.perf_counter()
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
        synchronize(device)
        log(dict(phase='train_epoch', epoch=epoch+1, training_seconds=time.perf_counter()-epoch_started,
                 training_problems=len(order)))
        progress['epoch'] = epoch+1
        stats = None
        stopping = False
        if (epoch+1) % eval_every == 0 or epoch+1 == t['epochs']:
            stats, elapsed = evaluate_timed(validation)
            log(dict(phase='overfit_evaluation' if overfit else 'validation', epoch=epoch+1,
                     evaluation_seconds=elapsed, evaluation_problems=len(validation),
                     evaluation_split=evaluation_split, **stats))
            if stats['total_loss'] < progress['best'] - t.get('min_delta', 0.):
                progress.update(best=stats['total_loss'], bad_epochs=0)
                if not overfit:
                    save_checkpoint(out/'best', model, opt, sched, dict(progress), config)
            else:
                progress['bad_epochs'] += 1
            stopping = progress['bad_epochs'] >= t.get('patience', 3)
            final_stats, final_eval_seconds = stats, elapsed
        if (epoch+1) % checkpoint_every == 0 or epoch+1 == t['epochs'] or stopping:
            checkpoint_started = time.perf_counter()
            # Overfit best is selected only among checkpointed epochs.
            if overfit:
                if stats is None:
                    stats, elapsed = evaluate_timed(validation)
                    log(dict(phase='overfit_evaluation', epoch=epoch+1, evaluation_seconds=elapsed,
                             evaluation_problems=len(validation), evaluation_split='train', **stats))
                    final_stats, final_eval_seconds = stats, elapsed
                if stats['total_loss'] < progress.get('checkpoint_best', float('inf')):
                    progress['checkpoint_best'] = stats['total_loss']
                    save_checkpoint(out/'best', model, opt, sched, dict(progress), config)
            save_checkpoint(out/'last', model, opt, sched, dict(progress), config)
            log(dict(phase='checkpoint', epoch=epoch+1, checkpoint_seconds=time.perf_counter()-checkpoint_started))
        if stopping:
            break
    if initial_overfit is not None and final_stats is not None:
        reduced = final_stats['primary_loss'] < initial_overfit['primary_loss']
        log(dict(phase='overfit_final', prediction_error_reduced=reduced,
                 evaluation_seconds=final_eval_seconds, reused_final_evaluation=True, **final_stats))
        if not reduced:
            raise RuntimeError('Overfit check failed: cost-to-go MSE did not decrease')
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
