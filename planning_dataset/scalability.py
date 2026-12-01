"""Resumable larger Blocksworld benchmark; exact labels from optimal plan suffixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import random
import re
import signal
import statistics
import threading
import time

from . import blocks
from .model import trajectory
from .pipeline import atomic_json, digest, export
from run_fd_benchmarks import Task, run_task

VERSION = 1
SIZES = (8, 10, 12, 15, 17)


def arrangement(objects, towers, rng):
    order = rng.sample(objects, len(objects))
    cuts = sorted(rng.sample(range(1, len(objects)), towers - 1))
    stacks = [order[a:b] for a, b in zip([0] + cuts, cuts + [len(objects)])]
    state = {'handempty'}
    for stack in stacks:
        state.update([f'ontable {stack[0]}', f'clear {stack[-1]}'])
        state.update(f'on {x} {y}' for y, x in zip(stack, stack[1:]))
    return sorted(state), [len(s) for s in stacks]


def generate(seed, per_size):
    rng = random.Random(seed)
    tasks, seen, configurations = [], set(), set()
    for n in SIZES:
        objects = [f'b{i}' for i in range(n)]
        # Include single tall towers, few towers, and many shorter towers.
        profiles = [1, 2, max(3, n // 2), 3, max(2, n // 3)]
        for index in range(per_size):
            for _ in range(10000):
                initial, ih = arrangement(objects, profiles[index % 5], rng)
                goal, gh = arrangement(objects, profiles[(index * 2 + 1) % 5], rng)
                changed = len({a for a in goal if a.startswith(('on ', 'ontable '))} - set(initial))
                signature = digest([objects, initial, goal])
                ik, gk = digest(initial), digest(goal)
                if changed < max(3, n // 3) or signature in seen or ik in configurations or gk in configurations or initial == goal:
                    continue
                assert blocks.valid(frozenset(initial), objects) and blocks.valid(frozenset(goal), objects)
                seen.add(signature)
                configurations.update([ik, gk])
                tasks.append(dict(problem_id='bw-large-' + signature[:20], objects=objects,
                                  initial=initial, goal=goal, initial_tower_heights=ih,
                                  goal_tower_heights=gh, changed_supports=changed))
                break
            else:
                raise ValueError('Could not generate diverse tasks')
    return tasks


def sample_trajectory(states, limit):
    if len(set(states)) != len(states):
        raise ValueError('Positive-cost optimal plan contains a repeated state')
    count = min(limit, len(states))
    indices = sorted({i * (len(states) - 1) // (count - 1) for i in range(count)}) if count > 1 else [0]
    return [dict(predicates=sorted(states[i]), optimal_cost_to_go=len(states) - 1 - i,
                 sources=['optimal'], label_method='optimal-plan-suffix') for i in indices]


def process_tree(root):
    """Sample resident memory of this worker's planner descendants, in KiB."""
    children = {}
    rss = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / 'status').read_text()
            parent = int(re.search(r'^PPid:\s+(\d+)', status, re.M)[1])
            match = re.search(r'^VmRSS:\s+(\d+)', status, re.M)
            children.setdefault(parent, []).append(int(entry.name))
            rss[int(entry.name)] = int(match[1]) if match else 0
        except (OSError, TypeError):
            continue
    pending = list(children.get(root, []))
    total = 0
    descendants = []
    while pending:
        pid = pending.pop()
        descendants.append(pid)
        total += rss.get(pid, 0)
        pending.extend(children.get(pid, []))
    return total, descendants


def worker(task, config, output):
    out = Path(output)
    pid = task['problem_id']
    record_path = out / 'records' / (pid + '.json')
    plan_path = out / 'plans' / (pid + '.json')
    attempt_path = out / 'attempts' / (pid + '.json')
    # Recover interruption between the verified record and metrics commits.
    if record_path.exists() and plan_path.exists() and not attempt_path.exists():
        saved = json.loads(plan_path.read_text()).get('planner_result')
        if saved is not None:
            atomic_json(attempt_path, saved)
            return saved
    peak = [0]
    stop = threading.Event()
    deadline = time.monotonic() + config['timeout']
    wall_timeout = [False]
    def monitor():
        while not stop.is_set():
            rss, descendants = process_tree(os.getpid())
            peak[0] = max(peak[0], rss)
            if time.monotonic() >= deadline and descendants:
                wall_timeout[0] = True
                for child in reversed(descendants):
                    try:
                        os.kill(child, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            stop.wait(.05)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        result = run_task(Task('blocks', pid, out / 'domain.pddl', out / 'problems' / (pid + '.pddl')),
                          Path(config['fd']), out / 'runs' / pid, 'astar(lmcut())', None,
                          config['timeout'], config['memory_mib'], False)
    finally:
        stop.set()
        thread.join()
    result.timeout = result.timeout or wall_timeout[0] or result.returncode in (21, 23, 24)
    metrics = asdict(result)
    logs = Path(result.stdout_file).read_text() + Path(result.stderr_file).read_text()
    memory_failure = result.returncode in (20, 22, 24) or bool(re.search(r'out of memory|bad_alloc|memory limit (?:reached|exceeded)|cannot allocate memory', logs, re.I))
    # Driver command echoes may contain "memory-limit"; only diagnostic text matches above.
    status = 'timeout' if result.timeout else 'memory_failure' if memory_failure else 'planner_failure'
    metrics.update(problem_id=pid, blocks=len(task['objects']), status=status,
                   sampled_peak_process_tree_rss_kib=peak[0], rss_sampling_interval_s=.05, memory_failure=memory_failure, wall_timeout=wall_timeout[0])
    try:
        if result.returncode == 0 and result.solved and not result.timeout and result.sas_plan_file:
            text = Path(result.sas_plan_file).read_text()
            plan = [line.strip()[1:-1] for line in text.splitlines() if line.strip().startswith('(')]
            certificate = re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)', text)
            if not certificate or int(certificate[1]) != len(plan) or result.plan_cost != len(plan) or result.plan_length != len(plan):
                raise ValueError('Invalid optimal plan certificate')
            actions = blocks.actions(task['objects'])
            states = trajectory(frozenset(task['initial']), plan, actions)
            if not frozenset(task['goal']) <= states[-1] or not all(blocks.valid(s, task['objects']) for s in states):
                raise ValueError('Invalid plan replay')
            samples = sample_trajectory(states, config['samples'])
            record = dict(problem_id=pid, domain_pddl=blocks.DOMAIN,
                          problem_pddl=blocks.problem(pid, task['objects'], task['initial'], task['goal']),
                          objects=task['objects'], initial_state=task['initial'], goal_predicates=task['goal'],
                          grounded_predicates=sorted(set().union(*(a.pre | a.add | a.delete for a in actions))),
                          optimal_cost=len(plan), sampled_states=samples)
            metrics.update(status='solved', labels=len(samples), verified_plan_length=len(plan))
            atomic_json(out / 'plans' / (pid + '.json'), dict(problem_id=pid, cost=len(plan), actions=plan, planner_result=metrics))
            atomic_json(out / 'records' / (pid + '.json'), record)
    except Exception as exc:
        metrics.update(status='verification_failure', verification_error=str(exc))
    atomic_json(out / 'attempts' / (pid + '.json'), metrics)
    return metrics


def summarize(out, tasks):
    rows = [json.loads(p.read_text()) for p in sorted((out / 'attempts').glob('*.json'))]
    summary = dict(generated=len(tasks), attempted=len(rows), complete=len(rows) == len(tasks), by_blocks={})
    for n in SIZES:
        rr = [r for r in rows if r['blocks'] == n]
        solved = [r for r in rr if r['status'] == 'solved']
        lengths = [r['verified_plan_length'] for r in solved]
        runtimes = [r['wall_time_s'] for r in rr]
        summary['by_blocks'][str(n)] = dict(
            generated=sum(len(t['objects']) == n for t in tasks), attempted=len(rr), solved=len(solved),
            success_rate=len(solved) / len(rr) if rr else None,
            plan_length_min=min(lengths, default=None), plan_length_max=max(lengths, default=None),
            plan_length_mean=statistics.mean(lengths) if lengths else None,
            planning_runtime_mean_s=statistics.mean(runtimes) if runtimes else None,
            planning_runtime_max_s=max(runtimes, default=None),
            peak_sampled_process_tree_rss_mib=max((r['sampled_peak_process_tree_rss_kib'] / 1024 for r in rr), default=None),
            peak_fd_reported_memory_mib=max((r['peak_memory_kb'] / 1024 for r in rr if r['peak_memory_kb'] is not None), default=None),
            timeouts=sum(r['status'] == 'timeout' for r in rr),
            memory_failures=sum(r['memory_failure'] for r in rr),
            other_failures=sum(r['status'] not in ('solved', 'timeout', 'memory_failure') for r in rr),
            grounded_predicates=n*n+2*n+1, labels=sum(r.get('labels', 0) for r in solved))
    atomic_json(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('blocksworld-scalability'))
    parser.add_argument('--per-size', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--memory-mib', type=int, default=8192)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--samples', type=int, default=50)
    args = parser.parse_args()
    if min(args.per_size, args.timeout, args.memory_mib, args.workers) < 1 or not 2 <= args.samples <= 50:
        parser.error('Positive limits required and samples must be 2..50')
    if not args.fd.is_file():
        parser.error('Fast Downward entry point missing')
    available = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1]) // 1024
    workers = min(args.workers, os.cpu_count() or 1, max(1, (available - 4096) // args.memory_mib))
    if available < args.memory_mib + 2048:
        parser.error('Insufficient available memory for one planner plus reserve')
    out = args.out.resolve()
    config = dict(fd=str(args.fd.resolve()), per_size=args.per_size, seed=args.seed,
                  timeout=args.timeout, memory_mib=args.memory_mib, samples=args.samples)
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ('problems', 'plans', 'records', 'attempts'):
        (out / name).mkdir(exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config'] != config or manifest['version'] != VERSION or manifest['domain_hash'] != digest(blocks.DOMAIN):
            parser.error('Resume configuration mismatch')
        tasks = manifest['tasks']
    else:
        tasks = generate(args.seed, args.per_size)
        atomic_json(manifest_path, dict(version=VERSION, config=config, domain_hash=digest(blocks.DOMAIN), tasks=tasks))
    (out / 'domain.pddl').write_text(blocks.DOMAIN)
    for task in tasks:
        (out / 'problems' / (task['problem_id'] + '.pddl')).write_text(blocks.problem(task['problem_id'], task['objects'], task['initial'], task['goal']))
    atomic_json(out / 'resources.json', dict(workers=workers, available_memory_mib=available, cpu_count=os.cpu_count()))
    pending = []
    for task in tasks:
        attempt = out / 'attempts' / (task['problem_id'] + '.json')
        if not attempt.exists() or (json.loads(attempt.read_text())['status'] == 'solved'
                                    and not (out / 'records' / (task['problem_id'] + '.json')).exists()):
            pending.append(task)
    print(f'workers={workers}, pending={len(pending)}', flush=True)
    export(out, tasks, args.seed)
    summarize(out, tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, t, config, str(out)) for t in pending]
        for future in as_completed(futures):
            row = future.result()
            print(json.dumps({k: row[k] for k in ('problem_id', 'blocks', 'status', 'wall_time_s')}), flush=True)
            export(out, tasks, args.seed)
            summarize(out, tasks)
    print(json.dumps(summarize(out, tasks), indent=2), flush=True)


if __name__ == '__main__':
    main()
