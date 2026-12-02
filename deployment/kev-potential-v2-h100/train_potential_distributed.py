#!/usr/bin/env python3
"""torchrun entry point: one replica per GPU, explicit summed LoRA/head gradients.

The unchanged single-process trainer remains responsible for overfit runs.
Global batch*accum has the same meaning as in that trainer, NOT per rank.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time
import torch
import torch.distributed as dist
from planning_dataset.potential_training import (MockPotentialModel, KevPotentialModel,
    load_split, balanced_subset, evaluate_problem, save_checkpoint, restore_checkpoint, synchronize)
from planning_dataset.distributed_potential import (broadcast_trainable, sum_gradients,
    replicas_equal, gather_rows, max_seconds)
from train_potential import mean_stats


def read_config(path):
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def run(c, mock=False, resume=None, smoke=False):
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    expected = c.get('distributed', {}).get('world_size', 4)
    if world != expected or world < 2:
        raise ValueError(f'Launch with torchrun --nproc_per_node={expected}')
    if c['mode'] != 'lora' or c['experiment'] not in ('pilot', 'full', 'distributed-smoke'):
        raise ValueError('Distributed entry point supports pilot/full/smoke only; use the existing trainer for overfit')
    if not mock and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required unless --mock is supplied')
    device = torch.device('cpu') if mock else torch.device('cuda', local_rank)
    if not mock:
        torch.cuda.set_device(device)
    dist.init_process_group(backend='gloo' if mock else 'nccl')
    wb = None
    try:
        t = c['train']
        if min(t['batch'], t['accum'], t['epochs']) < 1:
            raise ValueError('Positive batch, accumulation and epochs required')
        if t.get('evaluation_split', 'validation') != 'validation':
            raise ValueError('Pilot/full must retain the original validation split')
        torch.manual_seed(t.get('seed', 0))
        train = balanced_subset(load_split(c['data'], 'train'), c.get('train_problems', 800))
        validation = load_split(c['data'], 'validation')
        if {p.record['problem_id'] for p in train} & {p.record['problem_id'] for p in validation}:
            raise ValueError('Train/validation overlap')
        if mock:
            validation = validation[:c.get('mock_validation_problems', 5)]
        model = MockPotentialModel() if mock else KevPotentialModel(c['init_from'], str(device),
            t['checkpointing'], max_state=t.get('max_state', 2048))
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if not mock and not all('lora_' in n or 'head.' in n or 'trainable_tokens' in n for n in named):
            raise ValueError('Unexpected unfrozen parameters; refusing to synchronize the backbone')
        params = list(named.values())
        broadcast_trainable(params)
        torch.manual_seed(t.get('seed', 0)+rank)
        # Keep effective problem count/update identical to the single-GPU run.
        global_batch = t['batch']*t['accum']
        opt = torch.optim.AdamW(params, lr=t['lr'], weight_decay=0. if smoke else t['weight_decay'])
        steps = math.ceil(len(train)/global_batch)*t['epochs']
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t['lr'], total_steps=steps,
                                                   pct_start=.2 if steps == 10 else .1)
        progress = dict(epoch=0, step=0, best=float('inf'), bad_epochs=0)
        if resume:
            # Resume only a matching distributed run: changing topology alters
            # rank-specific dropout/RNG semantics and is deliberately rejected.
            meta = torch.load(Path(resume)/'distributed.pt', map_location='cpu', weights_only=False)
            if meta['world_size'] != world or meta['config'] != c:
                raise ValueError('Distributed resume requires identical configuration and world size')
            saved = restore_checkpoint(resume, model, opt, sched)
            progress = dict(saved['progress'])
            state = meta['rank_rng'][rank]
            torch.set_rng_state(state['cpu'])
            if not mock:
                torch.cuda.set_rng_state(state['cuda'], device)
            del meta, saved
        out = Path(c['output'])
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            (out/'config.json').write_text(json.dumps(c, indent=2))
            (out/'training_problem_ids.json').write_text(json.dumps([p.record['problem_id'] for p in train], indent=2))
            if c.get('wandb', {}).get('enabled'):
                import wandb
                wb = wandb.init(project=c['wandb'].get('project', 'kev-potentials'), config=c)
        dist.barrier()

        def log(row):
            if rank == 0:
                print(json.dumps(row), flush=True)
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                if wb:
                    wb.log(row)

        def save(path):
            state = dict(cpu=torch.get_rng_state(), cuda=None if mock else torch.cuda.get_rng_state(device))
            rng = [None]*world
            dist.all_gather_object(rng, state)
            if rank == 0:
                save_checkpoint(path, model, opt, sched, dict(progress), c)
                torch.save(dict(world_size=world, config=c, rank_rng=rng), Path(path)/'distributed.pt')
            dist.barrier()

        log(dict(phase='distributed_start', world_size=world, global_problems_per_update=global_batch,
                 device='cpu' if mock else torch.cuda.get_device_name(device),
                 train_problems=len(train), validation_problems=len(validation)))
        smoke_before = {n: p.detach().cpu().clone() for n, p in named.items()} if smoke else None
        for epoch in range(progress['epoch'], t['epochs']):
            model.train()
            order = list(train)
            random.Random(t.get('seed', 0)+epoch).shuffle(order)
            synchronize(device)
            dist.barrier()
            epoch_started = time.perf_counter()
            for offset in range(0, len(order), global_batch):
                group = order[offset:offset+global_batch]
                local = group[rank::world]
                opt.zero_grad(set_to_none=True)
                if not mock:
                    torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                started = time.perf_counter()
                rows = []
                for p in local:
                    loss, stats = evaluate_problem(model, p, t['auxiliary_loss_weight'])
                    (loss/len(group)).backward()
                    rows.append(stats)
                sum_gradients(params)
                group_norms = {}
                if smoke:
                    for key in (('logits',) if mock else ('lora_', 'head.')):
                        grads = [p.grad for n, p in named.items() if key in n and p.grad is not None]
                        norm = math.sqrt(sum(g.double().square().sum().item() for g in grads))
                        if not grads or not math.isfinite(norm) or norm <= 0:
                            raise RuntimeError(f'Invalid {key} gradients: {norm}')
                        group_norms[key] = norm
                norm = torch.nn.utils.clip_grad_norm_(params, t['gradient_clip'], error_if_nonfinite=True)
                opt.step()
                sched.step()
                synchronize(device)
                elapsed = max_seconds(time.perf_counter()-started, device)
                stats = mean_stats(gather_rows(rows))
                memories = [None]*world
                dist.all_gather_object(memories, dict(rank=rank, allocated_bytes=0 if mock else torch.cuda.max_memory_allocated(device),
                    reserved_bytes=0 if mock else torch.cuda.max_memory_reserved(device)))
                progress['step'] += 1
                log(dict(phase='train', epoch=epoch+1, step=progress['step'], world_size=world,
                         problems=len(group), gradient_norm=float(norm), lr=opt.param_groups[0]['lr'],
                         training_step_seconds=elapsed, seconds_per_problem=elapsed/len(group),
                         gpu_memory_by_rank=memories, **stats))
                if smoke:
                    equal = replicas_equal(params)
                    changed = [n for n, p in named.items() if not torch.equal(smoke_before[n], p.detach().cpu())]
                    classes = ('logits',) if mock else ('lora_', 'head.')
                    if not equal or any(not any(key in n for n in changed) for key in classes):
                        raise RuntimeError('Smoke test failed: replica mismatch or intended parameters not updated')
                    if any(stats[k] for k in ('admissibility_violations', 'consistency_violations', 'goal_state_violations')):
                        raise RuntimeError('Smoke test found empirical constraint violations')
                    report = dict(acceptance_passed=True, mock=mock, world_size=world, replicas_equal=equal,
                        gradient_group_norms=group_norms, updated_parameters_by_class={key:sum(key in n for n in changed) for key in classes},
                        training_step_seconds=elapsed, gpu_memory_by_rank=memories, **stats)
                    if rank == 0:
                        (out/'distributed-smoke.json').write_text(json.dumps(report, indent=2))
                    log(dict(phase='distributed_smoke', **report))
                    return
            elapsed = max_seconds(time.perf_counter()-epoch_started, device)
            log(dict(phase='train_epoch', epoch=epoch+1, training_seconds=elapsed, training_problems=len(train)))
            model.eval()
            dist.barrier()
            synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                rows = [evaluate_problem(model,p,t['auxiliary_loss_weight'])[1] for p in validation[rank::world]]
            synchronize(device)
            elapsed = max_seconds(time.perf_counter()-started, device)
            stats = mean_stats(gather_rows(rows))
            log(dict(phase='validation', epoch=epoch+1, evaluation_seconds=elapsed,
                     evaluation_split='validation', evaluation_problems=len(validation), **stats))
            progress['epoch'] = epoch+1
            improved = stats['total_loss'] < progress['best']-t.get('min_delta',0.)
            if improved:
                progress.update(best=stats['total_loss'],bad_epochs=0)
            else:
                progress['bad_epochs'] += 1
            started = time.perf_counter()
            if improved:
                save(out/'best')
            save(out/'last')
            log(dict(phase='checkpoint', epoch=epoch+1, checkpoint_seconds=max_seconds(time.perf_counter()-started,device)))
            if progress['bad_epochs'] >= t.get('patience',3):
                break
    finally:
        if wb:
            wb.finish()
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='One synchronized optimizer update; no training checkpoint')
    ap.add_argument('--resume')
    a = ap.parse_args()
    if a.smoke and a.resume:
        ap.error('--smoke does not accept --resume')
    run(read_config(a.config),a.mock,a.resume,a.smoke)


if __name__ == '__main__':
    main()
