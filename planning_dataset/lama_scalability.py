"""LAMA-first comparison on an existing larger Blocksworld experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import threading
import time

from . import blocks
from .model import trajectory
from .pipeline import atomic_json
from .scalability import process_tree, SIZES
from run_fd_benchmarks import Task, run_task, natural_key


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


def verify_plan(path, task, known_optimal):
    text = path.read_text()
    plan = [line.strip()[1:-1] for line in text.splitlines() if line.strip().startswith('(')]
    certificate = re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)', text)
    if not certificate or int(certificate[1]) != len(plan):
        raise ValueError('Missing or inconsistent unit-cost certificate')
    states = trajectory(frozenset(task['initial']), plan, blocks.actions(task['objects']))
    if not frozenset(task['goal']) <= states[-1] or not all(blocks.valid(s, task['objects']) for s in states):
        raise ValueError('Plan fails replay or goal validation')
    if known_optimal is not None and len(plan) < known_optimal:
        raise ValueError('Plan contradicts saved optimal reference')
    gap = len(plan) - known_optimal if known_optimal is not None else None
    return dict(problem_id=task['problem_id'], planner='lama-first', actions=plan,
                cost=len(plan), length=len(plan), source_certificate=str(path),
                trajectory=[sorted(s) for s in states], initial_state=task['initial'],
                goal_predicates=task['goal'], objects=task['objects'],
                known_optimal_cost=known_optimal, absolute_gap=gap,
                relative_gap_percent=100 * gap / known_optimal if known_optimal else None,
                solution_cost_upper_bound=len(plan),
                optimality_status=('matches_known_optimum' if gap == 0 else
                                   'suboptimal_to_known_optimum' if gap is not None else
                                   'optimality_unknown'))


def worker(task, config, output):
    out, source = Path(output), Path(config['source'])
    pid = task['problem_id']
    peak, wall_timeout = [0], [False]
    stop = threading.Event()
    deadline = time.monotonic() + config['timeout']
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
        result = run_task(Task('blocks', pid, source / 'domain.pddl', source / 'problems' / (pid + '.pddl')),
                          out / 'fd_alias_launcher.py', out / 'runs' / pid, '', 'lama-first',
                          config['timeout'], config['memory_mib'], False)
    finally:
        stop.set()
        thread.join()
    result.timeout = result.timeout or wall_timeout[0] or result.returncode in (21, 23, 24)
    row = asdict(result)
    logs = Path(result.stdout_file).read_text() + Path(result.stderr_file).read_text()
    memory_failure = result.returncode in (20, 22, 24) or bool(re.search(
        r'out of memory|bad_alloc|memory limit (?:reached|exceeded)|cannot allocate memory', logs, re.I))
    row.update(problem_id=pid, blocks=len(task['objects']), planner='lama-first',
               status='timeout' if result.timeout else 'memory_failure' if memory_failure else 'planner_failure',
               memory_failure=memory_failure, wall_timeout=wall_timeout[0],
               sampled_peak_process_tree_rss_mib=peak[0] / 1024, rss_sampling_interval_s=.05,
               known_optimal_cost=task['known_optimal_cost'], verified_plans=[])
    # Retain and replay every emitted certificate, including any produced before a resource failure.
    log_dir = Path(result.stdout_file).parent
    candidates = sorted(log_dir.glob(pid + '.sas_plan*'), key=natural_key)
    failures = []
    plans = []
    for index, certificate in enumerate(candidates):
        try:
            plan = verify_plan(certificate, task, task['known_optimal_cost'])
            target = out / 'all_plans' / f'{pid}-{index}.json'
            atomic_json(target, plan)
            plans.append(plan)
            row['verified_plans'].append(str(target))
        except Exception as exc:
            failures.append(dict(certificate=str(certificate), error=str(exc)))
    row['plan_validation_failures'] = failures
    if plans:
        plan = plans[0]  # lama-first's first solution, never an anytime improvement.
        if result.returncode == 0 and (result.plan_cost != plan['cost'] or result.plan_length != plan['length']):
            row.update(status='verification_failure', verification_error='Planner metrics disagree with certificate')
        else:
            row.update(status='solved', solution_cost=plan['cost'], verified_plan_length=plan['length'],
                       solution_cost_upper_bound=plan['cost'], absolute_gap=plan['absolute_gap'],
                       relative_gap_percent=plan['relative_gap_percent'], optimality_status=plan['optimality_status'])
            atomic_json(out / 'plans' / (pid + '.json'), plan)
    elif failures:
        row['status'] = 'verification_failure'
    atomic_json(out / 'attempts' / (pid + '.json'), row)
    return row


def mean(values):
    return statistics.mean(values) if values else None


def summarize(out, tasks):
    rows = [json.loads((out / 'attempts' / (t['problem_id'] + '.json')).read_text())
            for t in tasks if (out / 'attempts' / (t['problem_id'] + '.json')).exists()]
    summary = dict(problems=len(tasks), attempted=len(rows), complete=len(rows) == len(tasks), by_blocks={})
    for n in SIZES:
        rr = [r for r in rows if r['blocks'] == n]
        solved = [r for r in rr if r['status'] == 'solved']
        paired = [r for r in solved if r['known_optimal_cost'] is not None]
        lengths = [r['verified_plan_length'] for r in solved]
        runtimes = [r['wall_time_s'] for r in rr]
        rss = [r['sampled_peak_process_tree_rss_mib'] for r in rr]
        fd_memory = [r['peak_memory_kb'] / 1024 for r in rr if r['peak_memory_kb'] is not None]
        summary['by_blocks'][str(n)] = dict(
            problems=sum(len(t['objects']) == n for t in tasks), attempted=len(rr), solved=len(solved),
            success_rate=len(solved) / sum(len(t['objects']) == n for t in tasks),
            plan_length_min=min(lengths, default=None), plan_length_mean=mean(lengths), plan_length_max=max(lengths, default=None),
            planning_runtime_mean_s=mean(runtimes), planning_runtime_max_s=max(runtimes, default=None),
            mean_sampled_peak_process_tree_rss_mib=mean(rss), peak_sampled_process_tree_rss_mib=max(rss, default=None),
            mean_fd_reported_memory_mib=mean(fd_memory), peak_fd_reported_memory_mib=max(fd_memory, default=None),
            timeouts=sum(r['timeout'] for r in rr), memory_failures=sum(r['memory_failure'] for r in rr),
            other_failures=sum(r['status'] not in ('solved', 'timeout', 'memory_failure') for r in rr),
            known_optimal_comparisons=len(paired), matches_known_optimum=sum(r['absolute_gap'] == 0 for r in paired),
            absolute_gap_mean=mean([r['absolute_gap'] for r in paired]),
            absolute_gap_max=max((r['absolute_gap'] for r in paired), default=None),
            relative_gap_percent_mean=mean([r['relative_gap_percent'] for r in paired]),
            relative_gap_percent_max=max((r['relative_gap_percent'] for r in paired), default=None),
            unknown_optimum_upper_bounds=sum(r['known_optimal_cost'] is None for r in solved))
    atomic_json(out / 'summary.json', summary)
    for filename, table in [('metrics.csv', [dict(blocks=n, **summary['by_blocks'][str(n)]) for n in SIZES]),
                            ('comparison.csv', [{k: r.get(k) for k in (
                                'problem_id', 'blocks', 'status', 'solution_cost', 'known_optimal_cost',
                                'absolute_gap', 'relative_gap_percent', 'solution_cost_upper_bound',
                                'optimality_status', 'wall_time_s', 'sampled_peak_process_tree_rss_mib',
                                'peak_memory_kb', 'timeout', 'memory_failure')} for r in rows])]:
        if table:
            temp = out / (filename + '.tmp')
            with temp.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            temp.replace(out / filename)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('blocksworld-scalability'))
    parser.add_argument('--out', type=Path, default=Path('blocksworld-lama-first'))
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--memory-mib', type=int, default=8192)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error('Source and output must be separate directory trees')
    if min(args.timeout, args.memory_mib, args.workers) < 1:
        parser.error('Positive resource limits required')
    original = json.loads((source / 'manifest.json').read_text())
    config = dict(source=str(source), fd=original['config']['fd'], timeout=args.timeout, memory_mib=args.memory_mib,
                  alias='lama-first', source_manifest_hash=hashes(source)['manifest.json'])
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ('plans', 'all_plans', 'attempts'):
        (out / name).mkdir(exist_ok=True)
    if (out / 'manifest.json').exists():
        manifest = json.loads((out / 'manifest.json').read_text())
        if manifest['config'] != config or manifest['version'] != 1:
            parser.error('Resume configuration mismatch')
        tasks = manifest['tasks']
        if hashes(source) != manifest['protected_source_hashes']:
            parser.error('Source files have changed')
    else:
        tasks = []
        for original_task in original['tasks']:
            task = dict(original_task)
            path = source / 'records' / (task['problem_id'] + '.json')
            attempt = source / 'attempts' / (task['problem_id'] + '.json')
            task['known_optimal_cost'] = None
            if path.exists():
                reference, status = json.loads(path.read_text()), json.loads(attempt.read_text())
                if status['status'] != 'solved' or status['returncode'] != 0:
                    parser.error('Invalid optimal reference')
                task['known_optimal_cost'] = reference['optimal_cost']
            if (source / 'problems' / (task['problem_id'] + '.pddl')).read_text() != blocks.problem(
                    task['problem_id'], task['objects'], task['initial'], task['goal']):
                parser.error('Source PDDL does not match task')
            tasks.append(task)
        atomic_json(out / 'manifest.json', dict(version=1, config=config, tasks=tasks, protected_source_hashes=hashes(source)))
    # The shared runner places --alias after inputs. Move this driver option
    # before inputs without changing the preserved benchmark runner.
    (out / 'fd_alias_launcher.py').write_text(
        "import os, sys\n"
        "args = sys.argv[1:]\n"
        "index = args.index('--alias')\n"
        "alias = args[index:index + 2]\n"
        "del args[index:index + 2]\n"
        f"os.execv(sys.executable, [sys.executable, {config['fd']!r}] + alias + args)\n")
    available = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1]) // 1024
    if available < args.memory_mib + 2048:
        parser.error('Insufficient memory for planner plus reserve')
    workers = min(args.workers, os.cpu_count() or 1, max(1, (available - 4096) // args.memory_mib))
    pending = [t for t in tasks if not (out / 'attempts' / (t['problem_id'] + '.json')).exists()]
    atomic_json(out / 'resources.json', dict(workers=workers, available_memory_mib=available, cpu_count=os.cpu_count()))
    print(f'workers={workers}, pending={len(pending)}', flush=True)
    summarize(out, tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(worker, t, config, str(out)) for t in pending]):
            row = future.result()
            print(json.dumps({k: row.get(k) for k in ('problem_id', 'blocks', 'status', 'solution_cost', 'absolute_gap', 'wall_time_s')}), flush=True)
            summarize(out, tasks)
    manifest = json.loads((out / 'manifest.json').read_text())
    if hashes(source) != manifest['protected_source_hashes']:
        raise ValueError('Optimal experiment preservation check failed')
    atomic_json(out / 'preservation_report.json', dict(valid=True, protected_source_files=len(manifest['protected_source_hashes'])))
    print(json.dumps(summarize(out, tasks), indent=2), flush=True)


if __name__ == '__main__':
    main()
