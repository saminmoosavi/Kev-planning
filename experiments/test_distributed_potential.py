#!/usr/bin/env python3
"""Four CPU processes: exact ragged updates vs serial problem-level objective.

Run with torchrun --standalone --nproc_per_node=4 --module
experiments.test_distributed_potential --output /tmp/distributed-result.json
"""
import argparse
import copy
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from planning_dataset.potential_training import MockPotentialModel, load_split, balanced_subset, evaluate_problem
from planning_dataset.distributed_potential import broadcast_trainable, sum_gradients, replicas_equal, gather_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group('gloo')
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.manual_seed(100+rank)
        model = MockPotentialModel()
        model.register_parameter('unused', torch.nn.Parameter(torch.tensor(.7)))
        with torch.no_grad():
            model.logits.normal_(std=.05)
        broadcast_trainable(list(model.parameters()))
        reference = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
        serial_opt = torch.optim.AdamW(reference.parameters(), lr=.003, weight_decay=.1)
        problems = balanced_subset(load_split('blocksworld-repair-v1','train'),9)
        # Group of eight, unequal five, and one: some ranks receive no problems.
        for group in (problems[:8], problems[:5], problems[8:]):
            opt.zero_grad(set_to_none=True)
            serial_opt.zero_grad(set_to_none=True)
            for p in group[rank::world]:
                (evaluate_problem(model,p)[0]/len(group)).backward()
            sum_gradients(list(model.parameters()))
            for p in group:
                (evaluate_problem(reference,p)[0]/len(group)).backward()
            torch.testing.assert_close(model.logits.grad,reference.logits.grad,rtol=2e-5,atol=1e-6)
            assert model.unused.grad is None
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(reference.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            serial_opt.step()
            torch.testing.assert_close(model.logits,reference.logits,rtol=2e-5,atol=1e-6)
            torch.testing.assert_close(model.unused,reference.unused,rtol=0,atol=0)
            assert replicas_equal(list(model.parameters()))
        gathered = gather_rows([dict(id=p.record['problem_id']) for p in problems[rank::world]])
        assert sorted(r['id'] for r in gathered)==sorted(p.record['problem_id'] for p in problems)
        if rank==0:
            Path(a.output).write_text(json.dumps(dict(acceptance_passed=True,world_size=world,
                groups=[8,5,1], serial_updates_match=True, replicas_equal=True,
                unused_parameters_unchanged=True, partition_has_no_duplicates=True),indent=2))
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
