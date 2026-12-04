#!/usr/bin/env python3
"""Run actor_predictor_pddl's greedy loop with a frozen constrained potential."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


FACT_NAMES = {
    'the_hand_is_empty': 'handempty', 'is_on_the_table': 'ontable',
    'is_on_top_of': 'on', 'i_am_holding': 'holding', 'is_clear': 'clear',
}


def convert(state):
    return frozenset(' '.join((FACT_NAMES[f[0]], *f[1:])) for f in state)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--actor-repo', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--sets', nargs='+', default=['level2', 'level3', 'hard6', 'hard7'])
    ap.add_argument('--n-per-set', type=int, default=40)
    ap.add_argument('--predicate-chunk-size', type=int, default=4)
    ap.add_argument('--max-state', type=int, default=4096)
    ap.add_argument('--validate-only', action='store_true')
    args = ap.parse_args()
    if args.n_per_set < 1:
        raise ValueError('n-per-set must be positive')
    repo = Path(args.actor_repo).resolve()
    spec = importlib.util.spec_from_file_location('actor_greedy_original', repo / 'actor_eval/run_actor.py')
    actor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    if not set(args.sets) <= set(actor.SETS):
        raise ValueError('Use the existing 4–7 block actor test sets')
    items = actor.load_problems(args.sets, args.n_per_set)
    if not items:
        raise ValueError('No actor test problems loaded; build their curriculum dataset first')

    import torch
    from planning_dataset import blocks
    from planning_dataset.constraints import blocksworld_layer
    from planning_dataset.potential_training import Problem, features, synchronize

    # Check the full grounded transition semantics before running any model.
    for _, rec in items:
        world = actor.World(rec)
        source = {a.name: a for a in blocks.actions(world.problem.objects)}
        for a in world.space.actions:
            name = ' '.join(({'pick_up': 'pick-up', 'put_down': 'put-down'}.get(a.name, a.name), *a.args))
            ours = source.pop(name)
            # STRIPS Action fields in the actor repository are pre/add/delete.
            if (convert(a.pre), convert(a.add), convert(a.delete)) != (ours.pre, ours.add, ours.delete):
                raise ValueError('Action semantics mismatch: ' + name)
        if source:
            raise ValueError('Actor action universe is incomplete')
        if not blocks.valid(convert(world.problem.init), world.problem.objects):
            raise ValueError('Invalid converted initial state')
    print(json.dumps(dict(phase='interface_verified', problems=len(items))), flush=True)
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Actual KEV evaluation requires CUDA')
    output = Path(args.output)
    if output.exists():
        raise ValueError('Choose a new output directory')
    saved = torch.load(Path(args.checkpoint) / 'training.pt', map_location='cpu', weights_only=False)
    config, progress = saved['config'], saved['progress']
    os.environ['KEV_PREDICATE_CHUNK_SIZE'] = str(args.predicate_chunk_size)
    from planning_dataset.chunked_potential import ChunkedKevPotentialModel
    model = ChunkedKevPotentialModel(config['init_from'], 'cuda', False, max_state=args.max_state)
    missing, unexpected = model.load_state_dict(saved['model'], strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if unexpected or trainable.intersection(missing):
        raise ValueError('Checkpoint parameter mismatch')
    del saved
    model.eval()

    class Adapter:
        def prepare(self, rec):
            objects = rec['objects']
            initial, goal = convert(rec['init']), convert(rec['goal'])
            predicates = tuple(sorted(set().union(*(a.pre | a.add | a.delete for a in blocks.actions(objects)))))
            record = dict(problem_id=rec['name'], objects=objects, initial_state=sorted(initial),
                          goal_predicates=sorted(goal), grounded_predicates=list(predicates),
                          domain_pddl=blocks.DOMAIN,
                          problem_pddl=blocks.problem(rec['name'], objects, initial, goal))
            self.predicates = predicates
            self.layer = blocksworld_layer(record).to('cuda')
            p = Problem(record, predicates, [initial], torch.zeros(1, dtype=torch.float64))
            synchronize('cuda')
            started = time.perf_counter()
            self.weights = model(p).detach().double()
            synchronize('cuda')
            self.generation_seconds = time.perf_counter() - started
            self.cache, self.diagnostics = {}, []

        def advise(self, world, history, state):
            successors = sorted(world.space.succ[state], key=lambda e: actor.action_text(e[0]))
            states = [state] + [t for _, t in successors]
            for s in states:
                if s not in self.cache:
                    self.cache[s] = float(self.layer(self.weights, features([convert(s)], self.predicates, 'cuda')).heuristic[0])
            h = self.cache[state]
            self.diagnostics.append(dict(h=h, exact=world.space.d[state],
                admissibility=int(h > world.space.d[state] + 1e-7),
                consistency=sum(h > 1 + self.cache[t] + 1e-7 for _, t in successors),
                edges=len(successors)))
            ranked = sorted(((actor.action_text(a), self.cache[t]) for a, t in successors), key=lambda x: x[1])
            return dict(h=h, h_prev=self.cache[history[-1][0]] if history else None, ranked=ranked)

    output.mkdir(parents=True)
    adapter, rows = Adapter(), []
    started = time.perf_counter()
    with torch.inference_mode():
        for i, item in enumerate(items, 1):
            _, rec = item
            adapter.prepare(rec)
            row = actor.episode(item, 'heur_greedy', None, adapter, 1)
            d = adapter.diagnostics
            row.update(weight_generation_seconds=adapter.generation_seconds,
                       admissibility_violations=sum(x['admissibility'] for x in d),
                       consistency_violations=sum(x['consistency'] for x in d),
                       consistency_edges=sum(x['edges'] for x in d))
            rows.append(row)
            with (output / 'greedy.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(dict(completed=i, total=len(items), **row)), flush=True)
            model.encodings.clear()
            model._chunk_encodings.clear()
    summary = dict(checkpoint=args.checkpoint, checkpoint_epoch=progress['epoch'],
                   settings=vars(args), by_set=actor.summarize(rows),
                   wall_seconds=time.perf_counter()-started,
                   admissibility_violations=sum(r['admissibility_violations'] for r in rows),
                   consistency_violations=sum(r['consistency_violations'] for r in rows))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
