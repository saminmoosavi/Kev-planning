"""Explicit distributed synchronization for ragged problem-level objectives.

Each local loss is divided by the actual GLOBAL update-group size. Gradients
are SUM-reduced once per update. No samples are padded or repeated, including
when some ranks have no problems in a final group. Only trainable tensors are
communicated; the frozen KEV backbone is not wrapped in DDP.
"""
from collections import defaultdict
import torch
import torch.distributed as dist


def buckets(parameters, limit=4_000_000):
    groups = defaultdict(list)
    for p in parameters:
        groups[(p.device, p.dtype)].append(p)
    for ps in groups.values():
        part, size = [], 0
        for p in ps:
            if part and size+p.numel() > limit:
                yield part
                part, size = [], 0
            part.append(p)
            size += p.numel()
        if part:
            yield part


@torch.no_grad()
def broadcast_trainable(parameters):
    for part in buckets(parameters):
        flat = torch.cat([p.reshape(-1) for p in part])
        dist.broadcast(flat, src=0)
        offset = 0
        for p in part:
            p.copy_(flat[offset:offset+p.numel()].view_as(p))
            offset += p.numel()


@torch.no_grad()
def sum_gradients(parameters):
    ps = list(parameters)
    flags = torch.tensor([p.grad is not None for p in ps], dtype=torch.int32, device=ps[0].device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    active = []
    for p, present in zip(ps, flags.tolist()):
        if present:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            active.append(p)
        # If unused everywhere, leave None so AdamW also skips weight decay.
    for part in buckets(active):
        flat = torch.cat([p.grad.reshape(-1) for p in part])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        offset = 0
        for p in part:
            p.grad.copy_(flat[offset:offset+p.numel()].view_as(p))
            offset += p.numel()


@torch.no_grad()
def replicas_equal(parameters):
    ps = list(parameters)
    equal = torch.ones((), dtype=torch.int32, device=ps[0].device)
    for part in buckets(ps):
        flat = torch.cat([p.reshape(-1) for p in part])
        reference = flat.clone()
        dist.broadcast(reference, src=0)
        if not torch.equal(flat, reference):
            equal.zero_()
    dist.all_reduce(equal, op=dist.ReduceOp.MIN)
    return bool(equal.item())


def gather_rows(rows):
    gathered = [None]*dist.get_world_size()
    dist.all_gather_object(gathered, rows)
    return [row for rank_rows in gathered for row in rank_rows]


def max_seconds(seconds, device):
    value = torch.tensor(seconds, dtype=torch.float64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value)
