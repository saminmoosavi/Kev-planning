"""Problem-level potential learning; KEV imports are lazy and never needed for mocks."""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
import torch
from torch import nn
from . import blocks
from .constraints import blocksworld_layer

LEVELS = (-8., -4., -2., -1., 0., 1., 2., 4., 8.)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def features(states, predicates, device='cpu'):
    universe = set(predicates)
    if len(universe) != len(predicates):
        raise ValueError('Duplicate predicates')
    if any(not set(s) <= universe for s in states):
        raise ValueError('Unknown state predicate')
    return torch.tensor([[float(p in s) for p in predicates] for s in states], dtype=torch.float64, device=device)


@dataclass
class Problem:
    record: dict
    predicates: tuple
    states: list
    labels: torch.Tensor

    @classmethod
    def from_record(cls, r, split):
        if r['dataset_version'] != '1.0.0' or r['split'] != split or r['training_eligible'] != (split == 'train'):
            raise ValueError('Wrong release, split or eligibility')
        ps = tuple(r['grounded_predicates'])
        expected = set().union(*(a.pre | a.add | a.delete for a in blocks.actions(r['objects'])))
        if set(ps) != expected or len(set(ps)) != len(ps):
            raise ValueError('Predicate universe mismatch')
        ss = r['sampled_states']
        if not ss or any(s['label_method'] != 'reverse-bfs' for s in ss):
            raise ValueError('Require exact reverse-bfs labels, never timeout bounds')
        states = [frozenset(s['predicates']) for s in ss]
        y = torch.tensor([s['optimal_cost_to_go'] for s in ss], dtype=torch.float64)
        if not torch.isfinite(y).all() or (y < 0).any() or (y != y.round()).any():
            raise ValueError('Invalid exact costs')
        if any(not blocks.valid(s, r['objects']) for s in states):
            raise ValueError('Invalid Blocksworld state')
        if any((v == 0) != (set(r['goal_predicates']) <= s) for s, v in zip(states, y.tolist())):
            raise ValueError('Goal label mismatch')
        features(states, ps)
        return cls(r, ps, states, y)


def load_split(root, split):
    if split not in ('train', 'validation'):
        raise ValueError('Test and larger evaluation are intentionally unavailable before model selection')
    root = Path(root)
    release = json.loads((root / 'release_manifest.json').read_text())
    path = root / 'small' / (split + '.jsonl')
    if hashlib.sha256(path.read_bytes()).hexdigest() != release['public_data_sha256']['small/' + path.name]:
        raise ValueError('Dataset checksum mismatch')
    result = [Problem.from_record(json.loads(line), split) for line in path.read_text().splitlines()]
    if len(result) != {'train': 800, 'validation': 100}[split]:
        raise ValueError('Unexpected split size')
    if len({p.record['problem_id'] for p in result}) != len(result):
        raise ValueError('Duplicate problem IDs')
    return result


def balanced_subset(problems, count):
    """Deterministic round robin over (block count, complete/partial goal)."""
    groups = defaultdict(deque)
    for p in sorted(problems, key=lambda p: p.record['problem_id']):
        r = p.record
        groups[(len(r['objects']), blocks.valid(frozenset(r['goal_predicates']), r['objects']))].append(p)
    if not 0 < count <= len(problems):
        raise ValueError('Invalid subset size')
    selected = []
    while len(selected) < count:
        for key in sorted(groups):
            if groups[key] and len(selected) < count:
                selected.append(groups[key].popleft())
    return selected


def potential_loss(out, labels, auxiliary_weight=.1):
    primary = ((out.heuristic - labels) ** 2).mean()
    non_goal = labels > 0
    auxiliary = ((out.raw_heuristic[non_goal] - labels[non_goal]) ** 2).mean() if non_goal.any() else out.raw_heuristic.sum() * 0.
    return primary + auxiliary_weight * auxiliary, primary, auxiliary


class MockPotentialModel(nn.Module):
    """Shared predicate-type logits; variable object counts, no per-problem labels."""
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(5, len(LEVELS)))

    def forward(self, problem):
        kinds = ['clear', 'handempty', 'holding', 'on', 'ontable']
        ids = torch.tensor([kinds.index(p.split()[0]) for p in problem.predicates], device=self.logits.device)
        return self.logits[ids].softmax(-1).double() @ self.logits.new_tensor(LEVELS).double()


class KevPotentialModel(nn.Module):
    def __init__(self, checkpoint, device='cuda', checkpointing=True, max_state=2048):
        super().__init__()
        from kev.checkpoint import Checkpoint
        from kev.model import DecisionModel, load_tokenizer, training_context
        from peft import PeftModel
        context = training_context(max_state)
        self.encode_limits = {k: context[k] for k in ('max_state', 'max_branch')}
        ck = Checkpoint(checkpoint)
        if ck.full:
            raise ValueError('Continued LoRA training requires an adapter checkpoint')
        self.meta = ck.meta
        self.tokenizer = load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)
        self.kev = DecisionModel(ck.meta.base, self.tokenizer, device, revision=ck.meta.base_revision,
                                 head_dim=ck.meta.head_dim, option_isolation=ck.meta.option_isolation,
                                 dtype=torch.bfloat16)
        # Load the actual adapter configuration, including targets and token embeddings.
        self.kev.lm = PeftModel.from_pretrained(self.kev.lm, ck.path, is_trainable=True).to(device)
        self.kev.head.load_state_dict(ck.meta.head)
        self.kev.head.temperature = 1.
        self.kev.lm.config.use_cache = False
        if checkpointing:
            self.kev.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.encodings = {}

    def encode(self, problem):
        r = problem.record
        key = r['problem_id']
        if key not in self.encodings:
            rec = {'state': r['domain_pddl'] + '\n' + r['problem_pddl'] + '\nGrounded predicates:\n' + '\n'.join(problem.predicates),
                   'questions': [{'instr': f'Choose the signed planning potential weight for ({p}).',
                                  'options': [f'Potential weight {v:g}' for v in LEVELS], 'label': 0} for p in problem.predicates]}
            self.encodings[key] = self.kev.encode(self.tokenizer, rec, strict=True, **self.encode_limits)
        return self.encodings[key]

    def forward(self, problem):
        logits = self.kev(self.encode(problem))
        if len(logits) != len(problem.predicates):
            raise ValueError('KEV question/predicate ordering mismatch')
        z = torch.stack(logits).float()
        return z.softmax(-1).double() @ z.new_tensor(LEVELS).double()


def evaluate_problem(model, problem, auxiliary_weight=.1):
    device = next(model.parameters()).device
    synchronize(device)
    start = time.perf_counter()
    weights = model(problem)  # exactly one vector for all sampled states and successor checks
    synchronize(device)
    generated = time.perf_counter()
    layer = blocksworld_layer(problem.record).to(device)
    out = layer(weights.double(), features(problem.states, problem.predicates, device))
    labels = problem.labels.to(device)
    loss, primary, auxiliary = potential_loss(out, labels, auxiliary_weight)
    synchronize(device)
    constrained = time.perf_counter()
    non = labels > 0
    error = out.heuristic - labels
    actions = blocks.actions(problem.record['objects'])
    sources, targets = [], []
    for i, state in enumerate(problem.states):
        for a in actions:
            if a.pre <= state:
                sources.append(i)
                targets.append(a.apply(state))
    with torch.no_grad():
        if targets:
            successor_h = layer(weights.double(), features(targets, problem.predicates, device)).heuristic
            violations = int((out.heuristic[sources] > 1 + successor_h + 1e-7).sum())
        else:
            violations = 0
        stats = dict(primary_loss=float(primary.detach()), auxiliary_loss=float(auxiliary.detach()), total_loss=float(loss.detach()),
                     mae=float(error.abs().mean()), rmse=float(error.square().mean().sqrt()),
                     tightness=float((out.heuristic[non] / labels[non]).mean()) if non.any() else None,
                     zero_non_goal_frequency=float((out.heuristic[non] <= 1e-7).double().mean()) if non.any() else None,
                     admissibility_violations=int((error > 1e-7).sum()), consistency_violations=violations,
                     consistency_edges=len(targets), goal_state_violations=int((out.heuristic[~non] > 1e-7).sum()),
                     weight_generation_seconds=generated-start, constraint_seconds=constrained-generated)
    return loss, stats


def save_checkpoint(path, model, optimizer, scheduler, progress, config):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(model, KevPotentialModel):
        from dataclasses import replace
        from kev.checkpoint import write_meta
        model.kev.lm.save_pretrained(path)
        model.tokenizer.save_pretrained(path)
        write_meta(path, replace(model.meta, head=model.kev.head.state_dict(), temperature=1.))
        state = {k: v for k, v in model.state_dict().items() if k in dict(model.named_parameters()) and dict(model.named_parameters())[k].requires_grad}
    else:
        state = model.state_dict()
    torch.save(dict(model=state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    progress=progress, config=config, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), path / 'training.pt')


def restore_checkpoint(path, model, optimizer=None, scheduler=None):
    state = torch.load(Path(path) / 'training.pt', map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(state['model'], strict=False)
    trainable = {k for k, v in model.named_parameters() if v.requires_grad}
    if unexpected or trainable.intersection(missing):
        raise ValueError('Checkpoint does not cover trainable parameters')
    if optimizer is not None: optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None: scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state
