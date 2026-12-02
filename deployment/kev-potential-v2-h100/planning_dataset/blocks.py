"""Standard four-action, unit-cost Blocksworld adapter."""
from .model import Action

DOMAIN = '''(define (domain blocks)
 (:requirements :strips :typing)
 (:types block)
 (:predicates (on ?x - block ?y - block) (ontable ?x - block)
  (clear ?x - block) (holding ?x - block) (handempty))
 (:action pick-up :parameters (?x - block)
  :precondition (and (clear ?x) (ontable ?x) (handempty))
  :effect (and (holding ?x) (not (clear ?x)) (not (ontable ?x)) (not (handempty))))
 (:action put-down :parameters (?x - block) :precondition (holding ?x)
  :effect (and (ontable ?x) (clear ?x) (handempty) (not (holding ?x))))
 (:action stack :parameters (?x - block ?y - block)
  :precondition (and (holding ?x) (clear ?y))
  :effect (and (on ?x ?y) (clear ?x) (handempty) (not (holding ?x)) (not (clear ?y))))
 (:action unstack :parameters (?x - block ?y - block)
  :precondition (and (on ?x ?y) (clear ?x) (handempty))
  :effect (and (holding ?x) (clear ?y) (not (on ?x ?y)) (not (clear ?x)) (not (handempty)))))
'''

def actions(objects):
    result = []
    def add(name, pre, pos, neg):
        result.append(Action(name, frozenset(pre), frozenset(pos), frozenset(neg)))
    for x in objects:
        add(f'pick-up {x}', [f'clear {x}', f'ontable {x}', 'handempty'], [f'holding {x}'], [f'clear {x}', f'ontable {x}', 'handempty'])
        add(f'put-down {x}', [f'holding {x}'], [f'clear {x}', f'ontable {x}', 'handempty'], [f'holding {x}'])
        for y in objects:
            if x == y: continue
            add(f'stack {x} {y}', [f'holding {x}', f'clear {y}'], [f'on {x} {y}', f'clear {x}', 'handempty'], [f'holding {x}', f'clear {y}'])
            add(f'unstack {x} {y}', [f'on {x} {y}', f'clear {x}', 'handempty'], [f'holding {x}', f'clear {y}'], [f'on {x} {y}', f'clear {x}', 'handempty'])
    return result


def random_state(objects, rng):
    order = list(objects)
    rng.shuffle(order)
    towers = [[]]
    for x in order:
        if towers[-1] and rng.random() < .5: towers.append([])
        towers[-1].append(x)
    state = {'handempty'}
    for tower in towers:
        state.add(f'ontable {tower[0]}')
        state.add(f'clear {tower[-1]}')
        state.update(f'on {x} {y}' for y, x in zip(tower, tower[1:]))
    return frozenset(state)


def valid(state, objects):
    universe = {'handempty'} | {f'{p} {x}' for p in ('clear', 'ontable', 'holding') for x in objects} | {f'on {x} {y}' for x in objects for y in objects if x != y}
    if not state <= universe: return False
    held = [x for x in objects if f'holding {x}' in state]
    if len(held) > 1 or ('handempty' in state) != (not held): return False
    below = {}
    for x in objects:
        supports = [y for y in objects if f'on {x} {y}' in state]
        if len(supports) + (f'ontable {x}' in state) + (x in held) != 1: return False
        if supports: below[x] = supports[0]
        children = [y for y in objects if f'on {y} {x}' in state]
        if len(children) > 1: return False
        if (f'clear {x}' in state) != (not children and x not in held): return False
        if x in held and children: return False
    for x in objects:
        seen = set()
        while x in below:
            if x in seen: return False
            seen.add(x)
            x = below[x]
    return True


def problem(pid, objects, initial, goal):
    atoms = lambda values: ' '.join(f'({x})' for x in sorted(values))
    return f'(define (problem {pid}) (:domain blocks) (:objects {" ".join(objects)} - block) (:init {atoms(initial)}) (:goal (and {atoms(goal)})))\n'
