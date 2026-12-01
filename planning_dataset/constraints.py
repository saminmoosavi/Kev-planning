"""Differentiable signed-potential constraints. No solver or graph enumeration.

P(s)=phi(s)@w; h(s)=relu(L-P(s)). Grounded positive STRIPS input.
Static mutex facts must be sound invariants of the caller's domain.
"""
from dataclasses import dataclass
from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F
from .model import Action


@dataclass
class PotentialOutput:
    weights: torch.Tensor
    scale: torch.Tensor
    goal_lower_bound: torch.Tensor
    raw_heuristic: torch.Tensor
    heuristic: torch.Tensor
    mse: torch.Tensor | None


class PotentialConstraintLayer(nn.Module):
    """Compile one problem, then accept signed (..., predicates) weight tensors.

    Different problems may use separate modules and ragged_forward. No learned
    parameters live here. Defaults to float64 for reliable numerical verification.
    Max/min/ReLU are differentiable almost everywhere, using PyTorch subgradients
    at kinks. A clipped-zero heuristic can legitimately have zero MSE gradients.
    """
    def __init__(self, predicates: Sequence[str], actions: Sequence[Action],
                 goal_true: Sequence[str], goal_false: Sequence[str] = (), *,
                 complete_goal: bool = False, mutex_groups: Sequence[Sequence[str]] = (),
                 action_costs: Sequence[float] | None = None,
                 infer_goal_mutex: bool = True, dtype=torch.float64):
        super().__init__()
        self.predicates = tuple(predicates)
        if not self.predicates or len(set(self.predicates)) != len(self.predicates):
            raise ValueError('Predicate ordering must be nonempty and unique')
        index = {p:i for i,p in enumerate(self.predicates)}
        mutex = {p:set() for p in self.predicates}
        for group in mutex_groups:
            group = set(group)
            if not group <= index.keys(): raise ValueError('Unknown mutex predicate')
            for p in group: mutex[p].update(group-{p})
        def closure(true, false):
            true, false = set(true), set(false)
            if not (true | false) <= index.keys(): raise ValueError('Unknown predicate')
            false.update(q for p in true for q in mutex[p])
            if true & false: raise ValueError('Contradictory goal or action preconditions')
            return true, false
        def mask(values):
            return torch.tensor([float(p in values) for p in self.predicates],dtype=dtype)
        goal_true, supplied_false = set(goal_true), set(goal_false)
        if complete_goal: supplied_false.update(set(self.predicates)-goal_true)
        if infer_goal_mutex: goal_true, supplied_false = closure(goal_true,supplied_false)
        elif not (goal_true | supplied_false) <= index.keys() or goal_true & supplied_false:
            raise ValueError('Invalid goal predicates')
        self.register_buffer('goal_true',mask(goal_true))
        self.register_buffer('goal_unknown',mask(set(self.predicates)-goal_true-supplied_false))
        raw, fixed, uncertain_add, uncertain_delete = [], [], [], []
        for action in actions:
            if not (action.pre | action.add | action.delete) <= index.keys(): raise ValueError('Unknown action predicate')
            if action.add & action.delete: raise ValueError('Overlapping add/delete effects unsupported')
            true, false = closure(action.pre,())
            raw.append(mask(action.add)-mask(action.delete))
            fixed.append(mask(action.add & false)-mask(action.delete & true))
            uncertain_add.append(mask(action.add-true-false))
            uncertain_delete.append(mask(action.delete-true-false))
        shape = (0,len(index))
        for name,rows in [('action_effect_matrix',raw),('fixed_effect_matrix',fixed),
                          ('uncertain_add_matrix',uncertain_add),('uncertain_delete_matrix',uncertain_delete)]:
            self.register_buffer(name,torch.stack(rows) if rows else torch.empty(shape,dtype=dtype))
        costs = torch.ones(len(actions),dtype=dtype) if action_costs is None else torch.tensor(action_costs,dtype=dtype)
        if costs.shape != (len(actions),) or not torch.isfinite(costs).all() or (costs <= 0).any():
            raise ValueError('Require a finite positive cost for every action')
        self.register_buffer('action_costs',costs)

    def transition_upper_bounds(self, weights):
        """Upper bound P(t)-P(s) even when an effect may already hold.

        Blindly using add-minus-delete is unsound for general STRIPS. Fixed
        changes follow from preconditions/mutexes; uncertain changes maximize
        independently over their possible Boolean source values.
        """
        return (weights @ self.fixed_effect_matrix.T +
                weights.clamp_min(0) @ self.uncertain_add_matrix.T +
                (-weights).clamp_min(0) @ self.uncertain_delete_matrix.T)

    def normalize(self, weights):
        if weights.shape[-1:] != (len(self.predicates),) or not weights.is_floating_point():
            raise ValueError('Weights must be floating tensors ending in the predicate dimension')
        if weights.device != self.goal_true.device or weights.dtype != self.goal_true.dtype:
            raise ValueError('Move layer to the weights device and dtype before use')
        if not torch.isfinite(weights).all(): raise ValueError('Non-finite weights')
        if len(self.action_costs):
            largest = (self.transition_upper_bounds(weights)/self.action_costs).amax(dim=-1)
            if not torch.isfinite(largest).all():
                raise ValueError('Action potential overflow; use float64 or smaller input magnitudes')
            scale = largest.clamp_min(1)
        else:
            scale = torch.ones_like(weights.sum(dim=-1))
        return weights/scale.unsqueeze(-1), scale

    def goal_bound(self, weights):
        """Exact minimum over a Boolean relaxation of legal goal completions."""
        return weights @ self.goal_true + weights.clamp_max(0) @ self.goal_unknown

    def forward(self, weights, state_features, labels=None):
        """Shared states (S,P) or batched states (...,S,P), optional labels (...,S)."""
        normalized,scale = self.normalize(weights)
        state_features = torch.as_tensor(state_features,device=weights.device,dtype=weights.dtype)
        if state_features.ndim < 2 or state_features.shape[-1] != len(self.predicates) or state_features.shape[-2] == 0:
            raise ValueError('States must have shape (..., states, predicates)')
        if not torch.isfinite(state_features).all() or ((state_features != 0)&(state_features != 1)).any():
            raise ValueError('Predicate features must be finite Boolean indicators')
        bound = self.goal_bound(normalized)
        if not torch.isfinite(bound).all(): raise ValueError('Goal potential overflow')
        potential = (state_features * normalized.unsqueeze(-2)).sum(dim=-1)
        raw = bound.unsqueeze(-1)-potential
        if not torch.isfinite(raw).all(): raise ValueError('State potential overflow')
        heuristic = raw.clamp_min(0)
        loss = None
        if labels is not None:
            labels = torch.as_tensor(labels,device=weights.device,dtype=weights.dtype)
            if labels.shape != heuristic.shape or not torch.isfinite(labels).all() or (labels < 0).any():
                raise ValueError('Labels must be nonnegative, finite and match the heuristic shape')
            loss = F.mse_loss(heuristic,labels)
        return PotentialOutput(normalized,scale,bound,raw,heuristic,loss)


def ragged_forward(layers, weights, states, labels=None):
    """Variable predicate/state counts; combined loss weights states equally."""
    if not (len(layers)==len(weights)==len(states)) or not layers: raise ValueError('Mismatched or empty ragged batch')
    if labels is not None and len(labels)!=len(layers): raise ValueError('Mismatched labels')
    outputs = [layer(w,s,None if labels is None else labels[i]) for i,(layer,w,s) in enumerate(zip(layers,weights,states))]
    loss = None if labels is None else sum(o.mse*o.heuristic.numel() for o in outputs)/sum(o.heuristic.numel() for o in outputs)
    return outputs,loss


def blocksworld_layer(record, *, infer_goal_mutex=True, dtype=torch.float64):
    """Sound Blocksworld mutexes; complete positive states recognized structurally."""
    from . import blocks
    objects = record['objects']
    groups=[]
    for x in objects:
        groups.append([f'holding {x}',f'ontable {x}',*[f'on {x} {y}' for y in objects if x!=y]])
        groups.append(['handempty',f'holding {x}'])
        groups.append([f'clear {x}',f'holding {x}'])
        for y in objects:
            if x!=y: groups.append([f'clear {x}',f'on {y} {x}'])
    goal=record['goal_predicates']
    return PotentialConstraintLayer(record['grounded_predicates'],blocks.actions(objects),goal,
        complete_goal=blocks.valid(frozenset(goal),objects),mutex_groups=groups,
        infer_goal_mutex=infer_goal_mutex,dtype=dtype)


def sokoban_layer(record, *, infer_goal_mutex=True, dtype=torch.float64):
    """Ground local geometry and compile Sokoban invariants without search.

    Exactly k interchangeable boxes are conserved. The k positive target atoms
    therefore fix every box/clear fluent at a goal. Static adjacency stays true;
    only the robot's non-target location is unspecified. The generic Boolean
    bound still relaxes its exactly-one constraint (the offline oracle need not).
    """
    from .sokoban import Board
    meta=record['sokoban']
    board=Board(meta['n'],tuple(meta['floors']),tuple(meta['goals']))
    if len(board.goals)!=meta['boxes'] or len(set(board.goals))!=len(board.goals):
        raise ValueError('Box-count/goal invariant mismatch')
    expected=sorted('box-at '+board.name(x) for x in board.goals)
    if sorted(record['goal_predicates'])!=expected or record['grounded_predicates']!=board.predicates():
        raise ValueError('Sokoban metadata/predicates mismatch')
    actions=[]
    for (source,direction),target in board.links.items():
        a,b=board.name(source),board.name(target)
        actions.append(Action(f'move {a} {b} {direction}',
            frozenset([f'at-robot {a}',f'clear {b}',f'adjacent {a} {b} {direction}']),
            frozenset([f'at-robot {b}']),frozenset([f'at-robot {a}'])))
        dest=board.links.get((target,direction))
        if dest is not None:
            c=board.name(dest)
            actions.append(Action(f'push {a} {b} {c} {direction}',
                frozenset([f'at-robot {a}',f'box-at {b}',f'clear {c}',f'adjacent {a} {b} {direction}',f'adjacent {b} {c} {direction}']),
                frozenset([f'at-robot {b}',f'box-at {c}',f'clear {b}']),
                frozenset([f'at-robot {a}',f'box-at {b}',f'clear {c}'])))
    groups=[[f'at-robot {board.name(x)}' for x in board.floors]]
    for x in board.floors:
        name=board.name(x)
        groups.extend([[f'at-robot {name}',f'box-at {name}'],[f'box-at {name}',f'clear {name}']])
    true=set(expected)|set(board.static)|{f'clear {board.name(x)}' for x in board.floors if x not in board.goals}
    false={f'box-at {board.name(x)}' for x in board.floors if x not in board.goals}|{f'at-robot {board.name(x)}' for x in board.goals}|{f'clear {board.name(x)}' for x in board.goals}
    layer=PotentialConstraintLayer(record['grounded_predicates'],actions,sorted(true),sorted(false),
        mutex_groups=groups,infer_goal_mutex=infer_goal_mutex,dtype=dtype)
    layer.grounded_actions=tuple(actions)
    return layer
