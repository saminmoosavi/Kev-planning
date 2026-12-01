"""Strict optimal-only adapter around the existing benchmark runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
from run_fd_benchmarks import Task, run_task
from .blocks import DOMAIN, problem
from .model import trajectory


def solve(fd, root, pid, objects, initial, goal, actions, timeout):
    with TemporaryDirectory(prefix='fd-', dir=root) as tmp:
        work = Path(tmp)
        domain = work / 'domain.pddl'
        task = work / 'problem.pddl'
        domain.write_text(DOMAIN)
        task.write_text(problem(pid, objects, initial, goal))
        result = run_task(Task('blocks', pid, domain, task), Path(fd), work,
                          'astar(lmcut())', None, timeout, None, False)
        if result.returncode != 0 or result.timeout or not result.solved or not result.sas_plan_file:
            raise ValueError(f'Unverified planner result: {result}')
        content = Path(result.sas_plan_file).read_text()
        plan = [line.strip()[1:-1] for line in content.splitlines() if line.strip().startswith('(')]
        cost = re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)', content)
        if not cost or int(cost[1]) != len(plan) or result.plan_cost != len(plan) or result.plan_length != len(plan):
            raise ValueError('Inconsistent or missing unit-cost plan certificate')
        states = trajectory(initial, plan, actions)
        if not goal <= states[-1]: raise ValueError('Plan fails original goal')
        return plan, states


class PlannerRejected(ValueError):
    """Failed/unsolved result retained for domain-specific classification."""
    def __init__(self, result):
        self.result = result
        super().__init__(f'Unverified planner result: {result}')


def solve_text(fd, root, pid, domain_text, problem_text, replay, domain_name='sokoban', timeout=60):
    """Domain-independent optimal runner; callback validates and replays actions.

    Return the Result as well, so new pipelines retain durable call provenance.
    """
    with TemporaryDirectory(prefix='fd-', dir=root) as tmp:
        work = Path(tmp)
        domain, task = work/'domain.pddl', work/'problem.pddl'
        domain.write_text(domain_text)
        task.write_text(problem_text)
        result = run_task(Task(domain_name,pid,domain,task),Path(fd),work,
                          'astar(lmcut())',None,timeout,None,False)
        if result.returncode != 0 or result.timeout or not result.solved or not result.sas_plan_file:
            raise PlannerRejected(result)
        content=Path(result.sas_plan_file).read_text()
        plan=[line.strip()[1:-1] for line in content.splitlines() if line.strip().startswith('(')]
        cost=re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)',content)
        if not cost or int(cost[1])!=len(plan) or result.plan_cost!=len(plan) or result.plan_length!=len(plan):
            raise ValueError('Inconsistent or missing unit-cost plan certificate')
        return plan,replay(plan),result
