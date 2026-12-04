#!/usr/bin/env python3
"""Independent two-update timing diagnostic; no validation or checkpoint writes.

Same eight problems as the configured smoke test, repeated after startup to
separate per-rank compute, waiting, all-reduce and diagnostic overhead.
Use --mock for CPU verification. Actual KEV is loaded only without --mock.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
import torch
import torch.distributed as dist
from planning_dataset.chunked_potential import ChunkedKevPotentialModel
from planning_dataset.potential_v2_data import load_split
from planning_dataset.potential_training import MockPotentialModel,balanced_subset,evaluate_problem,synchronize
from planning_dataset.distributed_potential import broadcast_trainable,sum_gradients,replicas_equal,gather_rows
from train_potential_distributed import read_config


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',required=True)
    ap.add_argument('--steps',type=int,default=2)
    ap.add_argument('--output',default='potential-runs/v2-phase-profile')
    ap.add_argument('--log-every-chunks',type=int,default=4)
    ap.add_argument('--mock',action='store_true')
    a=ap.parse_args()
    if not 1<=a.steps<=3 or a.log_every_chunks<1:ap.error('Use 1..3 diagnostic updates and a positive progress interval')
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    if world!=4:ap.error('Use torchrun --nproc_per_node=4')
    c=read_config(a.config);t=c['train']
    device=torch.device('cpu') if a.mock else torch.device('cuda',local_rank)
    if not a.mock:torch.cuda.set_device(device)
    dist.init_process_group('gloo' if a.mock else 'nccl')
    out=Path(a.output)
    if rank==0:out.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    phase={'name':'initialization','step':0,'problem_id':None,'chunk_calls':0}
    def log(name,**values):
        row=dict(phase=name,rank=rank,**values)
        print(json.dumps(row),flush=True)
        with (out/f'rank-{rank}.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    def timed(function):
        synchronize(device)
        start=time.perf_counter()
        result=function()
        synchronize(device)
        return result,time.perf_counter()-start
    hook=None
    try:
        torch.manual_seed(t.get('seed',0))
        problems=balanced_subset(load_split(c['data'],'train'),c.get('train_problems',1200))
        random.Random(t.get('seed',0)).shuffle(problems)
        group=problems[:t['batch']*t['accum']]
        local=group[rank::world]
        model,load_seconds=timed(lambda:MockPotentialModel() if a.mock else ChunkedKevPotentialModel(
            c['init_from'],str(device),t['checkpointing'],max_state=t.get('max_state',4096)))
        model.train()
        named={n:p for n,p in model.named_parameters() if p.requires_grad}
        params=list(named.values())
        broadcast_trainable(params)
        torch.manual_seed(t.get('seed',0)+rank)
        opt=torch.optim.AdamW(params,lr=t['lr'],weight_decay=0.)
        total_steps=math.ceil(len(problems)/(t['batch']*t['accum']))*t['epochs']
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=t['lr'],total_steps=total_steps,
            pct_start=.2 if total_steps==10 else .1)
        if not a.mock:
            def chunk_progress(module,args):
                phase['chunk_calls']+=1
                if phase['chunk_calls']%a.log_every_chunks==1:
                    log('chunk_progress',step=phase['step'],problem_id=phase['problem_id'],
                        operation=phase['name'],model_calls_seen=phase['chunk_calls'],
                        questions_in_call=len(args[0]['decide_idx']))
            hook=model.kev.register_forward_pre_hook(chunk_progress)
        log('ready',model_load_seconds=load_seconds,mock=a.mock,
            chunk_size=None if a.mock else model.predicate_chunk_size,
            local_problems=[dict(id=p.record['problem_id'],blocks=len(p.record['objects']),predicates=len(p.predicates)) for p in local],
            hybrid=None if a.mock else model.kev.hybrid,
            attention_backend=None if a.mock else getattr(model.kev.lm.config,'_attn_implementation',None),
            fla_installed=importlib.util.find_spec('fla') is not None,
            torch_version=torch.__version__,
            base=None if a.mock else model.meta.base,
            base_revision=None if a.mock else model.meta.base_revision,
            gradient_checkpointing=None if a.mock else getattr(model.kev.lm,'is_gradient_checkpointing',None),
            gpu_total_bytes=0 if a.mock else torch.cuda.get_device_properties(device).total_memory)
        results=[]
        for step in range(1,a.steps+1):
            phase['step']=step
            dist.barrier();synchronize(device)
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            if not a.mock:torch.cuda.reset_peak_memory_stats(device)
            measurements=[];forward_total=backward_total=0.
            for p in local:
                phase.update(name='forward',problem_id=p.record['problem_id'],chunk_calls=0)
                log('forward_begin',step=step,problem_id=p.record['problem_id'])
                (loss,stats),forward=timed(lambda:evaluate_problem(model,p,t['auxiliary_loss_weight']))
                forward_total+=forward
                log('forward_end',step=step,problem_id=p.record['problem_id'],seconds=forward,
                    weight_generation_seconds=stats['weight_generation_seconds'],constraint_seconds=stats['constraint_seconds'])
                phase.update(name='backward',chunk_calls=0)
                log('backward_begin',step=step,problem_id=p.record['problem_id'])
                _,backward=timed(lambda:(loss/len(group)).backward())
                backward_total+=backward
                log('backward_end',step=step,problem_id=p.record['problem_id'],seconds=backward)
                measurements.append(dict(problem_id=p.record['problem_id'],forward_seconds=forward,backward_seconds=backward,**stats))
            # Explicit arrival barrier isolates rank imbalance from all-reduce.
            log('waiting_for_other_ranks',step=step)
            _,wait=timed(dist.barrier)
            _,reduction=timed(lambda:sum_gradients(params))
            def check_gradients():
                result={}
                for key in (('logits',) if a.mock else ('lora_','head.')):
                    grads=[p.grad for n,p in named.items() if key in n and p.grad is not None]
                    value=math.sqrt(sum(g.double().square().sum().item() for g in grads))
                    if not grads or not math.isfinite(value) or value<=0:raise RuntimeError(f'Invalid {key} gradients')
                    result[key]=value
                return result
            norms,checks=timed(check_gradients)
            def update():
                norm=torch.nn.utils.clip_grad_norm_(params,t['gradient_clip'],error_if_nonfinite=True)
                opt.step();sched.step()
                return float(norm)
            norm,optimizer=timed(update)
            elapsed=time.perf_counter()-start
            local_report=dict(step=step,rank=rank,local_forward_seconds=forward_total,
                local_backward_seconds=backward_total,arrival_wait_seconds=wait,
                gradient_reduction_seconds=reduction,gradient_check_seconds=checks,
                optimizer_seconds=optimizer,step_seconds=elapsed,gradient_norm=norm,
                gradient_group_norms=norms,problems=measurements,
                peak_allocated_bytes=0 if a.mock else torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=0 if a.mock else torch.cuda.max_memory_reserved(device))
            log('step_complete',**{k:v for k,v in local_report.items() if k!='rank'})
            ranks=gather_rows([local_report])
            equal=replicas_equal(params)
            if not equal:raise RuntimeError('Replica mismatch after optimizer update')
            result=dict(step=step,replicas_equal=equal,max_rank_step_seconds=max(r['step_seconds'] for r in ranks),ranks=ranks)
            results.append(result)
            if rank==0:
                report=dict(complete=step==a.steps,mock=a.mock,world_size=world,
                    chunk_size=None if a.mock else model.predicate_chunk_size,
                    repeated_global_problems=[p.record['problem_id'] for p in group],
                    model_checkpoint_saved=False,validation_run=False,
                    measured_steps=results,
                    scope='Diagnostic repeated updates only; first-use and subsequent-step costs are separate.')
                (out/'profile.json').write_text(json.dumps(report,indent=2))
                print(json.dumps(dict(phase='global_step_complete',step=step,max_rank_step_seconds=result['max_rank_step_seconds'])),flush=True)
        log('profile_complete',steps=a.steps,output=str(out))
    finally:
        if hook:hook.remove()
        dist.destroy_process_group()


if __name__=='__main__':main()
