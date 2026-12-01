#!/usr/bin/env python3
"""
Batch-run Fast Downward natively on PDDL benchmarks and summarize planning metrics.

Setup
-----
git clone https://github.com/aibasel/downward.git
cd downward
./build.py

git clone https://github.com/aibasel/downward-benchmarks.git

Usage
-----
python run_fd_benchmarks_patched.py \
  --fd /path/to/downward/fast-downward.py \
  --benchmarks /path/to/downward-benchmarks \
  --out results_fd \
  --search "astar(lmcut())" \
  --time-limit 60 \
  --max-tasks 20 \
  --debug

For satisficing planning:
python run_fd_benchmarks_patched.py \
  --fd /path/to/downward/fast-downward.py \
  --benchmarks /path/to/downward-benchmarks \
  --out results_lama \
  --alias seq-sat-lama-2011 \
  --time-limit 60
"""

from __future__ import annotations

import argparse
from datetime import datetime
import random
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class Task:
    domain: str
    problem: str
    domain_file: Path
    problem_file: Path


@dataclass
class Result:
    domain: str
    problem: str
    domain_file: str
    problem_file: str
    solved: bool
    timeout: bool
    returncode: int | None
    wall_time_s: float
    plan_cost: int | float | None
    plan_length: int | None
    expansions: int | None
    generated: int | None
    evaluated: int | None
    reopened: int | None
    search_time_s: float | None
    total_time_s: float | None
    peak_memory_kb: int | None
    command: str
    stdout_file: str
    stderr_file: str
    sas_plan_file: str | None
    error: str | None


def natural_key(path: Path) -> list[object]:
    parts = re.split(r"(\d+)", str(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def find_tasks(benchmarks: Path, include_domains: Optional[set[str]] = None) -> list[Task]:
    tasks: list[Task] = []

    for domain_dir in sorted([p for p in benchmarks.iterdir() if p.is_dir()], key=natural_key):
        domain_name = domain_dir.name
        if include_domains and domain_name not in include_domains:
            continue

        pddl_files = sorted(domain_dir.glob("*.pddl"), key=natural_key)
        if not pddl_files:
            continue

        canonical_domain = domain_dir / "domain.pddl"
        domain_files = [p for p in pddl_files if p.name.startswith("domain")]
        problem_files = [
            p for p in pddl_files
            if not p.name.startswith("domain")
            and not p.name.startswith("output")
            and not p.name.startswith("all")
        ]

        for problem in problem_files:
            domain_file = choose_domain_file(problem, canonical_domain, domain_files)
            if domain_file is None:
                continue
            tasks.append(
                Task(
                    domain=domain_name,
                    problem=problem.stem,
                    domain_file=domain_file.resolve(),
                    problem_file=problem.resolve(),
                )
            )

    return tasks


def choose_domain_file(problem: Path, canonical_domain: Path, domain_files: list[Path]) -> Optional[Path]:
    if canonical_domain.exists():
        return canonical_domain
    if not domain_files:
        return None
    if len(domain_files) == 1:
        return domain_files[0]

    stem = problem.stem
    candidates = [
        problem.with_name(f"domain-{stem}.pddl"),
        problem.with_name(f"domain_{stem}.pddl"),
        problem.with_name(f"{stem}-domain.pddl"),
        problem.with_name(f"{stem}_domain.pddl"),
    ]
    for c in candidates:
        if c.exists():
            return c

    return sorted(domain_files, key=natural_key)[0]


def parse_fd_output(text: str, plan_file: Optional[Path]) -> dict[str, object]:
    metrics: dict[str, object] = {
        "solved": False,
        "plan_cost": None,
        "plan_length": None,
        "expansions": None,
        "generated": None,
        "evaluated": None,
        "reopened": None,
        "search_time_s": None,
        "total_time_s": None,
        "peak_memory_kb": None,
    }

    if re.search(r"Solution found\.|Plan length:|Plan cost:", text):
        metrics["solved"] = True

    patterns = {
        "plan_cost": r"Plan cost:\s*([0-9]+(?:\.[0-9]+)?)",
        "plan_length": r"Plan length:\s*([0-9]+)",
        "expansions": r"Expanded\s+([0-9]+)\s+state",
        "generated": r"Generated\s+([0-9]+)\s+state",
        "evaluated": r"Evaluated\s+([0-9]+)\s+state",
        "reopened": r"Reopened\s+([0-9]+)\s+state",
        "search_time_s": r"Search time:\s*([0-9]+(?:\.[0-9]+)?)s",
        "total_time_s": r"Total time:\s*([0-9]+(?:\.[0-9]+)?)s",
        "peak_memory_kb": r"Peak memory:\s*([0-9]+)\s*KB",
    }

    for key, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if not matches:
            continue
        value = matches[-1]
        if key in {"plan_cost", "search_time_s", "total_time_s"}:
            num = float(value)
            metrics[key] = int(num) if key == "plan_cost" and num.is_integer() else num
        else:
            metrics[key] = int(value)

    if plan_file and plan_file.exists():
        plan_text = plan_file.read_text(errors="replace")
        action_lines = [
            line for line in plan_text.splitlines()
            if line.strip() and not line.lstrip().startswith(";")
        ]
        if action_lines:
            metrics["solved"] = True
        if metrics["plan_length"] is None and action_lines:
            metrics["plan_length"] = len(action_lines)

        if metrics["plan_cost"] is None:
            m = re.search(r";\s*cost\s*=\s*([0-9]+(?:\.[0-9]+)?)", plan_text)
            if m:
                num = float(m.group(1))
                metrics["plan_cost"] = int(num) if num.is_integer() else num

    return metrics


def run_task(
    task: Task,
    fd: Path,
    out_dir: Path,
    search: str,
    alias: Optional[str],
    time_limit: int,
    memory_limit: Optional[int],
    debug: bool,
) -> Result:
    safe_domain = re.sub(r"[^A-Za-z0-9_.-]+", "_", task.domain)
    safe_problem = re.sub(r"[^A-Za-z0-9_.-]+", "_", task.problem)

    task_out = out_dir / "logs" / safe_domain
    task_out.mkdir(parents=True, exist_ok=True)

    stdout_file = task_out / f"{safe_problem}.stdout.txt"
    stderr_file = task_out / f"{safe_problem}.stderr.txt"
    sas_plan_file = task_out / f"{safe_problem}.sas_plan"

    cmd = [
        sys.executable,
        str(fd),
        "--plan-file",
        str(sas_plan_file),
    ]

    if memory_limit is not None:
        cmd += ["--overall-memory-limit", f"{memory_limit}M"]

    cmd += [
        "--overall-time-limit",
        f"{time_limit}s",
        str(task.domain_file),
        str(task.problem_file),
    ]

    if alias:
        cmd += ["--alias", alias]
    else:
        cmd += ["--search", search]

    if debug:
        print("CMD:", " ".join(cmd), flush=True)

    start = time.perf_counter()
    timeout = False
    error = None
    returncode: int | None = None

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=time_limit + 20,
            cwd=str(task_out),
        )
        stdout = proc.stdout
        stderr = proc.stderr
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timeout = True
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        error = f"Python subprocess timeout after {time_limit + 20}s"

    wall_time = time.perf_counter() - start

    stdout_file.write_text(stdout, errors="replace")
    stderr_file.write_text(stderr, errors="replace")

    parsed = parse_fd_output(stdout + "\n" + stderr, sas_plan_file)
    solved = bool(parsed["solved"])

    fd_reported_timeout = bool(
        re.search(r"timeout|time limit has been reached|exit code: 21", stdout + stderr, re.IGNORECASE)
    )
    timeout = timeout or fd_reported_timeout

    if debug and not solved:
        print("STDOUT tail:")
        print("\n".join(stdout.splitlines()[-20:]))
        print("STDERR tail:")
        print("\n".join(stderr.splitlines()[-20:]))

    return Result(
        domain=task.domain,
        problem=task.problem,
        domain_file=str(task.domain_file),
        problem_file=str(task.problem_file),
        solved=solved,
        timeout=timeout,
        returncode=returncode,
        wall_time_s=round(wall_time, 4),
        plan_cost=parsed["plan_cost"],
        plan_length=parsed["plan_length"],
        expansions=parsed["expansions"],
        generated=parsed["generated"],
        evaluated=parsed["evaluated"],
        reopened=parsed["reopened"],
        search_time_s=parsed["search_time_s"],
        total_time_s=parsed["total_time_s"],
        peak_memory_kb=parsed["peak_memory_kb"],
        command=" ".join(cmd),
        stdout_file=str(stdout_file),
        stderr_file=str(stderr_file),
        sas_plan_file=str(sas_plan_file) if sas_plan_file.exists() else None,
        error=error,
    )


def write_results(results: list[Result], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [asdict(r) for r in results]
    fieldnames = list(rows[0].keys()) if rows else list(Result.__dataclass_fields__.keys())

    with (out_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (out_dir / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    (out_dir / "summary.json").write_text(json.dumps(summarize(results), indent=2))


def summarize(results: list[Result]) -> dict[str, object]:
    by_domain: dict[str, dict[str, object]] = {}

    for r in results:
        d = by_domain.setdefault(
            r.domain,
            {"tasks": 0, "solved": 0, "timeouts": 0},
        )
        d["tasks"] += 1
        d["solved"] += int(r.solved)
        d["timeouts"] += int(r.timeout)

    for domain, d in by_domain.items():
        solved_rows = [r for r in results if r.domain == domain and r.solved]
        d["coverage"] = d["solved"]
        d["coverage_fraction"] = round(d["solved"] / d["tasks"], 4) if d["tasks"] else 0.0
        d["avg_wall_time_s_solved"] = mean_or_none([r.wall_time_s for r in solved_rows])
        d["avg_plan_cost_solved"] = mean_or_none([r.plan_cost for r in solved_rows if r.plan_cost is not None])
        d["avg_plan_length_solved"] = mean_or_none([r.plan_length for r in solved_rows if r.plan_length is not None])

    solved_rows = [r for r in results if r.solved]
    return {
        "total_tasks": len(results),
        "total_solved": len(solved_rows),
        "coverage_fraction": round(len(solved_rows) / len(results), 4) if results else 0.0,
        "total_timeouts": sum(int(r.timeout) for r in results),
        "avg_wall_time_s_solved": mean_or_none([r.wall_time_s for r in solved_rows]),
        "avg_plan_cost_solved": mean_or_none([r.plan_cost for r in solved_rows if r.plan_cost is not None]),
        "avg_plan_length_solved": mean_or_none([r.plan_length for r in solved_rows if r.plan_length is not None]),
        "by_domain": by_domain,
    }


def mean_or_none(values: Iterable[int | float]) -> float | None:
    vals = list(values)
    if not vals:
        return None
    return round(sum(float(v) for v in vals) / len(vals), 4)


def std_dev(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return var ** 0.5


def _domain_metrics(results: list[Result]) -> dict[str, dict[str, object]]:
    """Compute per-domain metrics:
    - tasks, solved, success_rate
    - avg_solution_time (seconds) for solved tasks
    - planning_time_std (std dev of planning time for solved tasks)
    - mean_plan_cost across solved tasks
    """
    per_domain: dict[str, dict[str, object]] = {}

    # Group results by domain
    domain_to_results: dict[str, list[Result]] = {}
    for r in results:
        domain_to_results.setdefault(r.domain, []).append(r)

    for domain, rlist in domain_to_results.items():
        total = len(rlist)
        solved_list = [r for r in rlist if r.solved]
        solved_total = len(solved_list)
        # average solution time among solved
        avg_time = mean_or_none([r.wall_time_s for r in solved_list])
        # standard deviation of planning time among solved
        planning_time_std = std_dev([r.wall_time_s for r in solved_list]) if solved_list else 0.0
        # mean plan cost among solved (ignore None)
        solved_costs = [r.plan_cost for r in solved_list if r.plan_cost is not None]
        mean_cost = mean_or_none(solved_costs)

        per_domain[domain] = {
            "tasks": total,
            "solved": solved_total,
            "success_rate": round(solved_total / total, 4) if total else 0.0,
            "avg_solution_time_s": avg_time,
            "planning_time_std": planning_time_std,
            "mean_plan_cost": mean_cost,
        }

    return per_domain


def generate_plots(domain_summaries: dict[str, dict[str, object]], plots_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("Matplotlib not available; skipping plots.")
        return

    domains = sorted(domain_summaries.keys())
    if not domains:
        return

    # Prepare data, skip domains with missing metrics
    def gather(key):
        vals = []
        for d in domains:
            v = domain_summaries[d].get(key)
            if v is not None:
                vals.append(v)
            else:
                vals.append(0.0)
        return vals

    success_rates = gather("success_rate")
    avg_times = gather("avg_solution_time_s")
    mean_plan_costs = gather("mean_plan_cost")
    planning_time_std = gather("planning_time_std")

    x = list(range(len(domains)))
    width = 0.25

    # Success rate plot
    plt.figure(figsize=(12, 4))
    plt.bar([i - width for i in x], success_rates, width=width, label="Success Rate")
    plt.xticks(x, domains, rotation=45, ha="right")
    plt.ylabel("Rate")
    plt.title("Domain-wise Success Rate")
    plt.tight_layout()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(str(plots_dir / "domain_success_rate.png"))
    plt.close()

    # Average solution time plot
    plt.figure(figsize=(12, 4))
    plt.bar([i for i in x], avg_times, width=width, color="#1f77b4", label="Avg Solution Time (s)")
    plt.xticks(x, domains, rotation=45, ha="right")
    plt.ylabel("Seconds")
    plt.title("Domain-wise Average Solution Time")
    plt.tight_layout()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(str(plots_dir / "domain_solution_time.png"))
    plt.close()
    
    # Mean plan cost plot
    plt.figure(figsize=(12, 4))
    plt.bar([i for i in x], mean_plan_costs, width=width, color="#9467bd", label="Mean Plan Cost")
    plt.xticks(x, domains, rotation=45, ha="right")
    plt.ylabel("Cost")
    plt.title("Domain-wise Mean Plan Cost")
    plt.tight_layout()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(str(plots_dir / "domain_mean_plan_cost.png"))
    plt.close()

    # Planning time: mean with std deviation (error bars)
    plt.figure(figsize=(12, 4))
    plt.bar([i for i in x], avg_times, width=width, color="#1f77b4", label="Mean Planning Time (s)", alpha=0.9, yerr=planning_time_std, capsize=5)
    plt.xticks(x, domains, rotation=45, ha="right")
    plt.ylabel("Seconds")
    plt.title("Domain-wise Mean Planning Time with Std Dev")
    plt.tight_layout()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(str(plots_dir / "domain_planning_time_mean_with_std.png"))
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", required=True, type=Path, help="Path to fast-downward.py")
    parser.add_argument("--benchmarks", required=True, type=Path, help="Path to downward-benchmarks clone")
    parser.add_argument("--out", default=Path("results_fd"), type=Path)
    parser.add_argument("--domains", nargs="*", default=None, help="Optional domain folder names to include")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--time-limit", type=int, default=60, help="Per-task Fast Downward time limit in seconds")
    parser.add_argument("--memory-limit", type=int, default=None, help="Per-task memory limit in MB")
    parser.add_argument("--search", default="astar(lmcut())", help="Fast Downward search config")
    parser.add_argument("--alias", default=None, help="Fast Downward alias, e.g. seq-sat-lama-2011. Overrides --search.")
    parser.add_argument("--start-at", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None, help="Seed for random sampling when --max-tasks is used")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    args.fd = args.fd.expanduser().resolve()
    args.benchmarks = args.benchmarks.expanduser().resolve()
    args.out = args.out.expanduser().resolve()

    if not args.fd.exists():
        raise FileNotFoundError(f"Fast Downward script not found: {args.fd}")
    if not args.benchmarks.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {args.benchmarks}")

    include_domains = set(args.domains) if args.domains else None
    tasks_all = find_tasks(args.benchmarks, include_domains=include_domains)
    # Apply start-at first, then optional random sampling for max-tasks
    tasks_all = tasks_all[args.start_at:]
    if args.max_tasks is not None:
        pool = tasks_all
        max_tasks = min(args.max_tasks, len(pool))
        if args.seed is not None:
            random.seed(args.seed)
        tasks = random.sample(pool, max_tasks) if max_tasks > 0 else []
        print(f"Randomly sampling {len(tasks)} tasks from {len(pool)} eligible (seed={args.seed})")
        # Logging sampling decision
        try:
            # Ensure output directory exists before writing log
            args.out.mkdir(parents=True, exist_ok=True)
            log_path = args.out / "sampling.log"
            with log_path.open("a", encoding="utf-8") as f:
                ts = datetime.utcnow().isoformat()
                sampled_names = ",".join([f"{t.domain}/{t.problem}" for t in tasks[:6]])
                f.write(f"{ts} [FD] pool_size={len(pool)} max_tasks={args.max_tasks} seed={args.seed} sampled={len(tasks)} start_at={args.start_at} names={sampled_names}\n")
        except Exception:
            pass
    else:
        tasks = tasks_all

    print(f"Discovered {len(tasks)} tasks")
    print(f"Fast Downward: {args.fd}")
    print(f"Benchmarks: {args.benchmarks}")
    print(f"Output directory: {args.out}")

    if not tasks:
        print("No tasks found. Check that --benchmarks points to the root of downward-benchmarks.")
        return 2

    results: list[Result] = []
    args.out.mkdir(parents=True, exist_ok=True)

    for i, task in enumerate(tasks, start=1):
        print(f"[{i:04d}/{len(tasks):04d}] {task.domain}/{task.problem}", flush=True)
        result = run_task(
            task=task,
            fd=args.fd,
            out_dir=args.out,
            search=args.search,
            alias=args.alias,
            time_limit=args.time_limit,
            memory_limit=args.memory_limit,
            debug=args.debug,
        )
        results.append(result)
        # Persist incremental results is now done after all tasks complete

        status = "SOLVED" if result.solved else "FAILED"
        if result.timeout:
            status += "/TIMEOUT"
        print(
            f"    {status} rc={result.returncode} wall={result.wall_time_s:.2f}s "
            f"cost={result.plan_cost} len={result.plan_length} expanded={result.expansions}"
        )
    # After all tasks complete, write full results and domain-level metrics & plots
    write_results(results, args.out)

    domain_summaries = _domain_metrics(results)
    # Write domain summaries to JSON/CSV for quick inspection
    with (args.out / "domain_summaries.json").open("w") as f:
        json.dump(domain_summaries, f, indent=2)
    # CSV format for easy inspection in spreadsheets
    with (args.out / "domain_summaries.csv").open("w", newline="") as f:
        if domain_summaries:
            fieldnames = ["domain", "tasks", "solved", "success_rate", "avg_solution_time_s", "planning_time_std", "mean_plan_cost"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for domain, md in sorted(domain_summaries.items(), key=lambda kv: kv[0]):
                row = {k: md.get(k) for k in fieldnames if k != "domain"}
                row["domain"] = domain
                writer.writerow(row)

    # Plotting if matplotlib is available
    _plots_dir = args.out / "plots"
    _plots_dir.mkdir(parents=True, exist_ok=True)
    generate_plots(domain_summaries, _plots_dir)

    print("\nSummary")
    print(json.dumps(summarize(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
