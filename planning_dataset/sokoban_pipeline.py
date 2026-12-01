"""Resumable Sokoban generation using shared FD runner, SQLite and atomic commits."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import time
from .pipeline import atomic_json,digest
from .planner import solve_text,PlannerRejected
from .sokoban import Board,DOMAIN,GraphLimit,generate_tasks

VERSION=1
ROOT=Path(__file__).resolve().parents[1]


def append_json(path,value):
    with path.open('a') as stream:
        stream.write(json.dumps(value,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())


def worker(task,config,output):
    started=time.perf_counter();out=Path(output);pid=task['problem_id'];rng=random.Random(task['seed'])
    board=Board(task['n'],tuple(task['floors']),tuple(task['goals']));initial=(task['initial'][0],tuple(task['initial'][1]))
    if not board.valid(initial):raise ValueError('Invalid state')
    connection=sqlite3.connect(out/'cache.sqlite',timeout=120)
    calls=[];dead_sampled={};unverified=[];static_dead=board.static_dead_cells()
    def key(state):return digest([VERSION,DOMAIN,task['n'],task['floors'],task['goals'],state])
    def planner(state):
        try:
            plan,trajectory,result=solve_text(config['fd'],out/'work',pid,DOMAIN,board.problem(pid,state),lambda plan:board.replay(state,plan),timeout=config['timeout'])
            event=dict(problem_id=pid,state=[state[0],list(state[1])],status='optimal',cost=len(plan),returncode=result.returncode,timeout=result.timeout,wall_time_s=result.wall_time_s,command=result.command)
            return plan,trajectory
        except PlannerRejected as exc:
            event=dict(problem_id=pid,state=[state[0],list(state[1])],status='unsolvable' if exc.result.returncode in (10,11) else 'unverified',returncode=exc.result.returncode,timeout=exc.result.timeout,wall_time_s=exc.result.wall_time_s)
            raise
        except Exception as exc:
            event=dict(problem_id=pid,state=[state[0],list(state[1])],status='unverified',error=str(exc))
            raise
        finally:
            if 'event' in locals():calls.append(event);append_json(out/'planner_calls'/(pid+'.jsonl'),event)
    try:
        try:
            edges,distances=board.enumerate(initial,config['graph_limit']);method='reverse-bfs'
        except GraphLimit:
            edges=distances=None;method='fd'
        if distances is not None:
            if initial not in distances:raise ValueError('Constructed initial is unsolvable')
            plan=[];trajectory=[initial]
            while distances[trajectory[-1]]:
                action,target=next((a,s) for a,s in edges[trajectory[-1]] if distances.get(s)==distances[trajectory[-1]]-1)
                plan.append(action);trajectory.append(target)
            # Independent optimal PDDL solve also verifies every original problem.
            fdplan,_=planner(initial)
            if len(fdplan)!=len(plan):raise ValueError('Initial BFS/FD mismatch')
        else:
            plan,trajectory=planner(initial)
        selected={}
        def add(s,source):
            if s in selected:selected[s].add(source)
            elif len(selected)<config['samples']:selected[s]={source}
        for s in trajectory[:max(1,config['samples']//3)]:add(s,'optimal')
        state=initial
        for _ in range(config['samples']*12):
            choices=list(board.successors(state))
            if not choices:state=initial;continue
            _,state=rng.choice(choices)
            if distances is not None and state not in distances:state=initial;continue
            add(state,'random')
            if len(selected)>=2*config['samples']//3:break
        for _ in range(config['samples']*30):
            state=rng.choice(trajectory)
            for _ in range(rng.randint(1,6)):
                choices=list(board.successors(state))
                if not choices:break
                _,state=rng.choice(choices)
            if distances is not None and state not in distances:continue
            add(state,'perturbed_optimal')
            if len(selected)>=config['samples']:break
        for state in trajectory:add(state,'optimal')
        labels=[]
        for state,sources in selected.items():
            if not board.valid(state):raise ValueError('Invalid sampled state')
            cached=connection.execute('SELECT cost FROM costs WHERE key=?',(key(state),)).fetchone()
            if distances is not None:
                cost=distances[state]
                if cached and cached[0]!=cost:raise ValueError('Cache mismatch')
            elif cached:cost=cached[0]
            else:
                status=connection.execute('SELECT status FROM statuses WHERE key=?',(key(state),)).fetchone()
                if board.static_dead(state) or (status and status[0]=='unsolvable'):
                    dead_sampled[state]='static_dead_square' if board.static_dead(state) else 'fd_proved_unsolvable';continue
                try:cost=len(planner(state)[0])
                except PlannerRejected as exc:
                    if exc.result.returncode in (10,11):
                        dead_sampled[state]='fd_proved_unsolvable'
                        with connection:connection.execute('INSERT OR REPLACE INTO statuses VALUES (?,?)',(key(state),'unsolvable'))
                    else:unverified.append([state[0],list(state[1])])
                    continue
            if config['verify_all'] and state!=initial:
                independently=len(planner(state)[0])
                if independently!=cost:raise ValueError('Sampled BFS/FD cost mismatch')
            with connection:connection.execute('INSERT OR IGNORE INTO costs VALUES (?,?)',(key(state),cost))
            labels.append(dict(predicates=sorted(board.atoms(state)),optimal_cost_to_go=cost,sources=sorted(sources),label_method=method))
        if not labels:raise ValueError('No verified finite labels')
        if edges is not None:
            dead=[s for s in edges if s not in distances]
            sidecar=dict(problem_id=pid,complete=True,encoding='[robot_cell, sorted_box_cells]; cell=row*n+col',
                unsolvable_states=[[s[0],list(s[1])] for s in sorted(dead)],
                static_dead_square_states=sum(bool(set(s[1])&static_dead) for s in dead),
                static_dead_cells=sorted(static_dead),dynamic_deadlock_states=sum(not bool(set(s[1])&static_dead) for s in dead))
        else:
            sidecar=dict(problem_id=pid,complete=False,encoding='[robot_cell, sorted_box_cells]; cell=row*n+col',
                unsolvable_states=[dict(state=[s[0],list(s[1])],reason=reason) for s,reason in dead_sampled.items()],unverified_states=unverified,static_dead_cells=sorted(static_dead))
        atomic_json(out/'deadlocks'/(pid+'.json'),sidecar)
        original_goal=sorted('box-at '+board.name(x) for x in board.goals)
        record=dict(problem_id=pid,domain_pddl=DOMAIN,problem_pddl=board.problem(pid,initial),
            objects=[*(board.name(x) for x in board.floors),'left','right','up','down'],grounded_predicates=board.predicates(),
            initial_state=sorted(board.atoms(initial)),goal_predicates=original_goal,optimal_cost=len(plan),sampled_states=labels,
            sokoban=dict(n=board.n,boxes=task['boxes'],floors=list(board.floors),goals=list(board.goals),initial=task['initial'],
                layout_key=task['layout_key'],split=task['split'],label_method=method,reachable_states=len(edges) if edges else None,
                solvable_states=len(distances) if distances else None,deadlock_states=len(sidecar['unsolvable_states']),
                graph_complete=edges is not None,static_deadlock_states=sidecar.get('static_dead_square_states'),
                dynamic_deadlock_states=sidecar.get('dynamic_deadlock_states'),elapsed_s=time.perf_counter()-started,
                fd_verified_samples=len(labels) if config['verify_all'] else 1))
        atomic_json(out/'plans'/(pid+'.json'),dict(problem_id=pid,cost=len(plan),actions=plan))
        atomic_json(out/'records'/(pid+'.json'),record)
        return pid
    finally:connection.close()


def export(out,tasks):
    counts={}
    for split in ['train','validation','test']:
        temp=out/(split+'.jsonl.tmp');count=0
        with temp.open('w') as stream:
            for task in tasks:
                path=out/'records'/(task['problem_id']+'.json')
                if task['split']==split and path.exists():stream.write(json.dumps(json.loads(path.read_text()),sort_keys=True)+'\n');count+=1
            stream.flush();os.fsync(stream.fileno())
        temp.replace(out/(split+'.jsonl'));counts[split]=count
    atomic_json(out/'checkpoint.json',dict(completed=sum(counts.values()),target=len(tasks),splits=counts))
    return counts


def summary(out,tasks,elapsed):
    rows=[json.loads((out/'records'/(t['problem_id']+'.json')).read_text()) for t in tasks if (out/'records'/(t['problem_id']+'.json')).exists()]
    groups={}
    for n,k in [(5,1),(5,2),(6,2),(6,3)]:
        rr=[r for r in rows if (r['sokoban']['n'],r['sokoban']['boxes'])==(n,k)]
        states=sum(r['sokoban']['reachable_states'] or 0 for r in rr);dead=sum(r['sokoban']['deadlock_states'] for r in rr if r['sokoban']['graph_complete'])
        groups[f'{n}x{n}-{k}box']=dict(problems=len(rr),samples=sum(len(r['sampled_states']) for r in rr),
            reachable_states=states,deadlock_states=dead,deadlock_frequency=dead/states if states else None,
            reachable_counts=[r['sokoban']['reachable_states'] for r in rr],optimal_costs=[r['optimal_cost'] for r in rr],
            fallback_problems=sum(not r['sokoban']['graph_complete'] for r in rr))
    calls=[json.loads(l) for p in (out/'planner_calls').glob('*.jsonl') for l in p.read_text().splitlines()]
    keys=defaultdict(set)
    for r in rows:keys[r['sokoban']['split']].add(r['sokoban']['layout_key'])
    overlap={a+'/'+b:len(keys[a]&keys[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    report=dict(problems=len(rows),sampled_states=sum(len(r['sampled_states']) for r in rows),elapsed_s=elapsed,by_configuration=groups,
        layout_overlap=overlap,unique_layouts=len(set().union(*keys.values())) if keys else 0,
        fd_calls=len(calls),fd_optimal=sum(c['status']=='optimal' for c in calls),fd_proved_unsolvable=sum(c['status']=='unsolvable' for c in calls),
        fd_unverified=sum(c['status']=='unverified' for c in calls),timeouts=sum(c.get('timeout',False) for c in calls),
        estimated_1000_s=elapsed*1000/len(rows) if rows else None)
    atomic_json(out/'summary.json',report);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=Path('sokoban-pilot'))
    parser.add_argument('--problems',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--samples',type=int,default=50)
    parser.add_argument('--graph-limit',type=int,default=100000)
    parser.add_argument('--timeout',type=int,default=60)
    parser.add_argument('--verify-all',action='store_true')
    parser.add_argument('--generator',type=Path)
    args=parser.parse_args()
    if min(args.problems,args.workers,args.samples,args.graph_limit,args.timeout)<=0 or args.samples>50:parser.error('Require positive counts and samples <=50')
    if not args.fd.is_file():parser.error('Missing planner')
    out=args.out.resolve()
    # Refuse writing into any existing Blocksworld/oracle artifact tree.
    protected=['dataset-1000','pilot-bfs','pilot-fd','pilot-v2-bfs','pilot-v2-fd','oracle-results','oracle-results-pilot','constraint-results','constraint-results-final','constraint-results-pilot','conservative-oracle-results','conservative-oracle-pilot']
    if any(out==ROOT/name or ROOT/name in out.parents for name in protected):parser.error('Protected existing artifact directory')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error('Output directory already in use')
    for directory in ['work','records','plans','deadlocks','planner_calls']:(out/directory).mkdir(exist_ok=True)
    started=time.perf_counter()
    config=dict(fd=str(args.fd.resolve()),samples=args.samples,graph_limit=args.graph_limit,timeout=args.timeout,verify_all=args.verify_all)
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['config']!=config or manifest['seed']!=args.seed or manifest['count']!=args.problems or manifest['domain_hash']!=digest(DOMAIN):parser.error('Resume configuration mismatch')
        tasks=manifest['tasks']
    else:
        generator=args.generator.resolve() if args.generator else out/'upstream-generator'
        if not generator.exists():
            subprocess.run(['g++','-O2',str(ROOT/'vendor/sokoban/sokoban-generator-typed.cpp'),'-o',str(generator)],check=True)
        tasks,rejections=generate_tasks(args.problems,args.seed,generator)
        manifest=dict(version=VERSION,domain_hash=digest(DOMAIN),config=config,seed=args.seed,count=args.problems,tasks=tasks,
            generation_rejections=rejections,upstream_revision='e6277fbd0b516e345c06f21be9816af63ab816c2',
            generation_elapsed_s=time.perf_counter()-started)
        atomic_json(manifest_path,manifest)
    with sqlite3.connect(out/'cache.sqlite') as connection:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE IF NOT EXISTS costs (key TEXT PRIMARY KEY,cost INTEGER NOT NULL CHECK(cost>=0))')
        connection.execute('CREATE TABLE IF NOT EXISTS statuses (key TEXT PRIMARY KEY,status TEXT NOT NULL)')
    pending=[t for t in tasks if not (out/'records'/(t['problem_id']+'.json')).exists()]
    failures_path=out/'failures.jsonl';export(out,tasks);last_export=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(worker,t,config,str(out)):t for t in pending}
        for future in as_completed(futures):
            task=futures[future]
            try:print('Committed',future.result(),flush=True)
            except Exception as exc:append_json(failures_path,dict(problem_id=task['problem_id'],error=str(exc)));print('Rejected',task['problem_id'],str(exc),flush=True)
            if time.monotonic()-last_export>2:export(out,tasks);last_export=time.monotonic()
    counts=export(out,tasks)
    previous=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else None
    elapsed=time.perf_counter()-started
    # Preserve original generation timing on no-op resumes; record resume overhead separately.
    if not pending and previous:elapsed=previous['elapsed_s']
    report=summary(out,tasks,elapsed);print(json.dumps(report,indent=2))
    return int(sum(counts.values())!=args.problems)

if __name__=='__main__':raise SystemExit(main())
