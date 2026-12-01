"""Deterministic generation, durable per-problem commits, caching and exports."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import time
from . import blocks
from .model import reverse_bfs
from .planner import solve

VERSION = 1

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def generate(count, seed, minimum, maximum):
    rng = random.Random(seed)
    seen = set()
    tasks = []
    attempts = 0
    while len(tasks) < count:
        attempts += 1
        if attempts > max(10000, count * 1000):
            raise ValueError("Cannot generate requested number of unique tasks; widen block range")
        n = minimum + len(tasks) % (maximum - minimum + 1)
        objects = [f'b{i}' for i in range(n)]
        initial = blocks.random_state(objects, rng)
        target = blocks.random_state(objects, rng)
        # Alternate complete and partial goals, including multi-tower configurations.
        candidates = sorted(target - {'handempty'})
        goal = frozenset(rng.sample(candidates, rng.randint(1, len(candidates)))) if rng.random() < .5 else target
        signature = digest([objects, sorted(initial), sorted(goal)])
        if signature in seen or goal <= initial: continue
        seen.add(signature)
        tasks.append(dict(problem_id='bw-' + signature[:20], objects=objects,
                          initial=sorted(initial), goal=sorted(goal), seed=rng.getrandbits(64)))
    return tasks


def sample(initial, optimal_states, actions, limit, rng):
    selected = {}
    def add(state, source):
        if state in selected: selected[state].add(source)
        elif len(selected) < limit: selected[state] = {source}
    # Reserve room for each source even when optimal paths are long.
    for state in optimal_states[:max(1, limit // 3)]: add(state, 'optimal')
    state = initial
    for _ in range(limit * 10):
        applicable = [a for a in actions if a.pre <= state]
        state = rng.choice(applicable).apply(state)
        add(state, 'random')
        if len(selected) >= max(1, 2 * limit // 3): break
    for _ in range(limit * 20):
        state = rng.choice(optimal_states)
        for _ in range(rng.randint(1, 5)):
            state = rng.choice([a for a in actions if a.pre <= state]).apply(state)
        add(state, 'perturbed_optimal')
        if len(selected) >= limit: break
    for state in optimal_states: add(state, 'optimal')
    return selected


def worker(task, config, output):
    out = Path(output)
    pid = task['problem_id']
    objects = task['objects']
    initial, goal = frozenset(task['initial']), frozenset(task['goal'])
    actions = blocks.actions(objects)
    if not blocks.valid(initial, objects): raise ValueError('Invalid initial state')
    plan, optimal_states = solve(config['fd'], out / 'work', pid, objects, initial, goal, actions, config['timeout'])
    selected = sample(initial, optimal_states, actions, config['samples'], random.Random(task['seed']))
    distances = reverse_bfs(initial, goal, actions, config['bfs_limit']) if config['labeler'] == 'reverse-bfs' else None
    if distances is not None and distances.get(initial) != len(plan):
        raise ValueError('BFS and Fast Downward optimal costs disagree')
    connection = sqlite3.connect(out / 'cache.sqlite', timeout=120)
    records = []
    try:
        for state, sources in selected.items():
            if not blocks.valid(state, objects): raise ValueError('Invalid sampled state')
            key = digest([VERSION, blocks.DOMAIN, objects, sorted(goal), sorted(state)])
            cached = connection.execute('SELECT cost FROM costs WHERE key=?', (key,)).fetchone()
            if distances is not None:
                cost = distances[state]
                if cached and cached[0] != cost: raise ValueError('Cache and BFS disagree')
            elif cached:
                cost = cached[0]
            else:
                suffix, _ = solve(config['fd'], out / 'work', pid, objects, state, goal, actions, config['timeout'])
                cost = len(suffix)
            with connection:
                connection.execute('INSERT OR IGNORE INTO costs VALUES (?, ?)', (key, cost))
            records.append(dict(predicates=sorted(state), optimal_cost_to_go=cost,
                                sources=sorted(sources), label_method=config['labeler']))
    finally:
        connection.close()
    record = dict(problem_id=pid, domain_pddl=blocks.DOMAIN,
                  problem_pddl=blocks.problem(pid, objects, initial, goal), objects=objects,
                  grounded_predicates=sorted(set().union(*(a.pre | a.add | a.delete for a in actions))),
                  initial_state=sorted(initial), goal_predicates=sorted(goal),
                  optimal_cost=len(plan), sampled_states=records)
    atomic_json(out / 'plans' / (pid + '.json'), dict(problem_id=pid, cost=len(plan), actions=plan))
    # This final rename is the checkpoint/commit marker; exports are derived from it.
    atomic_json(out / 'records' / (pid + '.json'), record)
    return pid


def export(out, tasks, seed):
    ids = [t['problem_id'] for t in tasks]
    random.Random(seed).shuffle(ids)
    n = len(ids)
    train_end, validation_end = int(.8 * n), int(.9 * n)
    splits = {pid: ('train' if i < train_end else 'validation' if i < validation_end else 'test') for i, pid in enumerate(ids)}
    counts = {}
    for split in ('train', 'validation', 'test'):
        temp = out / (split + '.jsonl.tmp')
        count = 0
        with temp.open('w') as stream:
            for task in tasks:
                pid = task['problem_id']
                path = out / 'records' / (pid + '.json')
                if splits[pid] == split and path.exists():
                    stream.write(json.dumps(json.loads(path.read_text()), sort_keys=True) + '\n')
                    count += 1
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(out / (split + '.jsonl'))
        counts[split] = count
    atomic_json(out / 'checkpoint.json', dict(completed=sum(counts.values()), target=n, splits=counts))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=Path('dataset'))
    parser.add_argument('--problems', type=int, default=1000)
    parser.add_argument('--min-blocks', type=int, default=3)
    parser.add_argument('--max-blocks', type=int, default=6)
    parser.add_argument('--samples', type=int, default=50)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--labeler', choices=['fd', 'reverse-bfs'], default='fd')
    parser.add_argument('--bfs-limit', type=int, default=100000)
    args = parser.parse_args()
    if not (3 <= args.min_blocks <= args.max_blocks <= 6): parser.error('Require 3 <= min <= max <= 6')
    if min(args.problems, args.samples, args.workers, args.timeout, args.bfs_limit) <= 0 or args.samples > 50:
        parser.error('Positive counts required; samples must be <= 50')
    if not args.fd.is_file(): parser.error('Fast Downward script missing')
    config = vars(args).copy()
    config['fd'] = str(args.fd.resolve())
    out = args.out.resolve()
    config.pop('out')
    config.pop('workers')
    out.mkdir(parents=True, exist_ok=True)
    # A run owns this directory. Kernel releases flock automatically after interruption.
    import fcntl
    lock = (out / '.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Output directory is in use by another coordinator')
    for name in ('work', 'records', 'plans'): (out / name).mkdir(exist_ok=True)
    manifest = out / 'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['config'] != config or saved['version'] != VERSION or saved['domain_hash'] != digest(blocks.DOMAIN):
            parser.error('Resume configuration differs; use a new output directory')
        tasks = saved['tasks']
    else:
        tasks = generate(args.problems, args.seed, args.min_blocks, args.max_blocks)
        atomic_json(manifest, dict(version=VERSION, config=config, domain_hash=digest(blocks.DOMAIN), tasks=tasks))
    with sqlite3.connect(out / 'cache.sqlite') as connection:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE IF NOT EXISTS costs (key TEXT PRIMARY KEY, cost INTEGER NOT NULL CHECK(cost >= 0))')
    pending = [t for t in tasks if not (out / 'records' / (t['problem_id'] + '.json')).exists()]
    failures = []
    export(out, tasks, args.seed)
    last_export = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, t, config, str(out)): t for t in pending}
        for future in as_completed(futures):
            task = futures[future]
            try:
                print('Committed', future.result(), flush=True)
            except Exception as exc:
                failures.append(dict(problem_id=task['problem_id'], error=str(exc)))
                print('Rejected', task['problem_id'], str(exc), flush=True)
            # Per-problem records are already durable; throttle full-file exports.
            if time.monotonic() - last_export >= 2:
                export(out, tasks, args.seed)
                last_export = time.monotonic()
            atomic_json(out / 'failures.json', failures)
    counts = export(out, tasks, args.seed)
    print(json.dumps(counts), flush=True)
    return int(sum(counts.values()) != args.problems)

if __name__ == '__main__':
    raise SystemExit(main())
