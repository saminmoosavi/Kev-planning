"""Unit-cost Sokoban adapter: unlabeled boxes; full board dimensions exclude no cells.

Walking and pushing both cost one. Encoding adapted from upstream typed Sokoban.
State: (robot cell index, sorted tuple of occupied box cells).
"""
from collections import deque
from dataclasses import dataclass
import random
import re
import subprocess
from .pipeline import digest

DOMAIN='''(define (domain sokoban)
 (:requirements :strips :typing)
 (:types loc dir)
 (:predicates (at-robot ?l - loc) (box-at ?l - loc) (clear ?l - loc)
              (adjacent ?a - loc ?b - loc ?d - dir))
 (:action move :parameters (?from - loc ?to - loc ?d - dir)
  :precondition (and (at-robot ?from) (clear ?to) (adjacent ?from ?to ?d))
  :effect (and (at-robot ?to) (not (at-robot ?from))))
 (:action push :parameters (?from - loc ?box - loc ?to - loc ?d - dir)
  :precondition (and (at-robot ?from) (box-at ?box) (clear ?to)
                     (adjacent ?from ?box ?d) (adjacent ?box ?to ?d))
  :effect (and (at-robot ?box) (box-at ?to) (clear ?box)
               (not (at-robot ?from)) (not (box-at ?box)) (not (clear ?to)))))
'''
DIRECTIONS=((0,-1,'left'),(0,1,'right'),(-1,0,'up'),(1,0,'down'))
CONFIGS=((5,1),(5,2),(6,2),(6,3))


def transformed(cells,n,k):
    result=[]
    for cell in cells:
        r,c=divmod(cell,n)
        if k>=4:c=n-1-c
        for _ in range(k%4):r,c=c,n-1-r
        result.append(r*n+c)
    return tuple(sorted(result))


def layout_key(n,floors):
    # Ignore targets, robot and boxes: geometry alone owns a split.
    return digest([n,min(transformed(floors,n,k) for k in range(8))])


def layout_split(key):
    value=int(key,16)%10
    return 'train' if value<8 else 'validation' if value==8 else 'test'


class GraphLimit(ValueError):pass

@dataclass
class Board:
    n:int
    floors:tuple
    goals:tuple

    def __post_init__(self):
        self.floors=tuple(sorted(self.floors));self.goals=tuple(sorted(self.goals))
        self.floor_set=set(self.floors)
        if len(self.floor_set)!=len(self.floors) or not set(self.goals)<=self.floor_set:raise ValueError('Invalid board')
        if any(x<0 or x>=self.n*self.n for x in self.floors):raise ValueError('Invalid cell')
        self.links={}
        for cell in self.floors:
            r,c=divmod(cell,self.n)
            for dr,dc,name in DIRECTIONS:
                y=(r+dr)*self.n+c+dc
                if 0<=r+dr<self.n and 0<=c+dc<self.n and y in self.floor_set:self.links[cell,name]=y
        self.static=frozenset(f'adjacent {self.name(x)} {self.name(y)} {d}' for (x,d),y in self.links.items())

    def name(self,x):return f'f{x//self.n}-{x%self.n}f'
    def goal(self,s):return set(s[1])==set(self.goals)
    def valid(self,s):
        return len(s)==2 and s[0] in self.floor_set and len(s[1])==len(self.goals) and len(set(s[1]))==len(s[1]) and set(s[1])<=self.floor_set and s[0] not in s[1] and tuple(sorted(s[1]))==s[1]

    def successors(self,s):
        robot,boxes=s;occupied=set(boxes)
        for _,_,direction in DIRECTIONS:
            target=self.links.get((robot,direction))
            if target is None:continue
            if target not in occupied:
                yield f'move {self.name(robot)} {self.name(target)} {direction}',(target,boxes)
            else:
                dest=self.links.get((target,direction))
                if dest is not None and dest not in occupied:
                    yield f'push {self.name(robot)} {self.name(target)} {self.name(dest)} {direction}',(target,tuple(sorted(occupied-{target}|{dest})))

    def atoms(self,s):
        if not self.valid(s):raise ValueError('Invalid Sokoban state')
        return self.static|{f'at-robot {self.name(s[0])}'}|{f'box-at {self.name(x)}' for x in s[1]}|{f'clear {self.name(x)}' for x in self.floors if x not in s[1]}

    def predicates(self):
        return sorted(self.static|{f'{p} {self.name(x)}' for x in self.floors for p in ['at-robot','box-at','clear']})

    def problem(self,pid,s):
        atoms=lambda values:' '.join('('+a+')' for a in sorted(values))
        return f'(define (problem {pid}) (:domain sokoban) (:objects {" ".join(self.name(x) for x in self.floors)} - loc left right up down - dir) (:init {atoms(self.atoms(s))}) (:goal (and {atoms("box-at "+self.name(x) for x in self.goals)})))\n'

    def replay(self,initial,plan):
        states=[initial]
        for action in plan:
            choices=dict(self.successors(states[-1]))
            if action not in choices:raise ValueError('Inapplicable planner action '+action)
            states.append(choices[action])
        if not self.goal(states[-1]):raise ValueError('Planner did not reach the goal')
        return states

    def enumerate(self,initial,limit=100000):
        if not self.valid(initial):raise ValueError('Invalid initial state')
        reverse={initial:[]};edges={};queue=deque([initial])
        while queue:
            source=queue.popleft();edges[source]=list(self.successors(source))
            for action,target in edges[source]:
                if target not in reverse:
                    if len(reverse)>=limit:raise GraphLimit(f'Reachable graph exceeds {limit} states')
                    reverse[target]=[];queue.append(target)
                reverse[target].append(source)
        distances={s:0 for s in reverse if self.goal(s)};queue=deque(distances)
        while queue:
            state=queue.popleft()
            for predecessor in reverse[state]:
                if predecessor not in distances:distances[predecessor]=distances[state]+1;queue.append(predecessor)
        return edges,distances

    def static_dead_cells(self):
        # Reverse single-box pushes ignoring other boxes: necessary reachability.
        reachable=set(self.goals);queue=deque(self.goals)
        while queue:
            current=queue.popleft()
            for _,_,d in DIRECTIONS:
                prior=self.links.get((current,d));support=self.links.get((prior,d))
                if support is not None and prior not in reachable:reachable.add(prior);queue.append(prior)
        return self.floor_set-reachable

    def static_dead(self,s):return bool(set(s[1])&self.static_dead_cells())


def reverse_construct(board,boxes,rng,steps):
    # Inverse walk and inverse push retain an explicit forward solvability witness.
    state=(rng.choice(sorted(board.floor_set-set(boxes))),tuple(sorted(boxes)))
    path=[state];undo=[];pulls=0
    for _ in range(steps):
        robot,boxes=state;occupied=set(boxes);options=[]
        for _,_,d in DIRECTIONS:
            dest=board.links.get((robot,d))
            if dest is None or dest in occupied:continue
            options.append((f'move {board.name(dest)} {board.name(robot)} '+{'left':'right','right':'left','up':'down','down':'up'}[d],(dest,boxes),False))
            opposite={'left':'right','right':'left','up':'down','down':'up'}[d]
            box=board.links.get((robot,opposite))
            if box in occupied:
                nxt=(dest,tuple(sorted(occupied-{box}|{robot})))
                options.append((f'push {board.name(dest)} {board.name(robot)} {board.name(box)} {opposite}',nxt,True))
        if not options:break
        pull_options=[x for x in options if x[2]]
        action,state,is_pull=rng.choice(pull_options if pull_options and rng.random()<.6 else options)
        pulls+=is_pull;undo.append(action);path.append(state)
    return state,list(reversed(undo)),pulls


def generate_tasks(count,seed,generator):
    rng=random.Random(seed);tasks=[];seen=set();rejections=[]
    for attempt in range(count*1000):
        if len(tasks)==count:break
        n,k=CONFIGS[len(tasks)%4];upstream_seed=rng.randrange(1,2**30)
        try:
            proc=subprocess.run([str(generator),'-n',str(n),'-b','1','-w',str(rng.randint(1,6)),'-s',str(upstream_seed)],capture_output=True,text=True,timeout=2)
            if proc.returncode:raise ValueError(f'generator exit {proc.returncode}')
            init=proc.stdout.split('(:init',1)[1].split('(:goal',1)[0]
            floors={int(r)*n+int(c) for r,c in re.findall(r'\(clear f(\d+)-(\d+)f\)',init)}
            floors.update(int(r)*n+int(c) for r,c in re.findall(r'\(at box\d+ f(\d+)-(\d+)f\)',init))
            # Perturb upstream wall geometry; no perimeter is added to its n*n board.
            for _ in range(rng.randint(1,n)):
                x=rng.randrange(n*n)
                if x in floors:floors.remove(x)
                else:floors.add(x)
            if len(floors)<n*n//2 or len(floors)>n*n-2:continue
            provisional=Board(n,tuple(floors),())
            connected={next(iter(sorted(floors)))};queue=deque(connected)
            while queue:
                x=queue.popleft()
                for _,_,d in DIRECTIONS:
                    y=provisional.links.get((x,d))
                    if y is not None and y not in connected:connected.add(y);queue.append(y)
            if connected!=floors:continue
            goals=tuple(sorted(rng.sample(sorted(floors),k)));board=Board(n,tuple(floors),goals)
            initial,witness,pulls=reverse_construct(board,goals,rng,rng.randint(20,180))
            if pulls<1 or board.goal(initial):continue
            board.replay(initial,witness)
            signature=digest([n,sorted(floors),goals,initial]);key=layout_key(n,floors)
            if signature in seen:continue
            seen.add(signature)
            tasks.append(dict(problem_id='sk-'+signature[:20],n=n,boxes=k,floors=sorted(floors),goals=list(goals),
                initial=[initial[0],list(initial[1])],witness=witness,layout_key=key,split=layout_split(key),seed=rng.getrandbits(64),
                upstream_seed=upstream_seed,reverse_pulls=pulls))
        except (ValueError,IndexError,subprocess.TimeoutExpired) as exc:
            rejections.append(dict(attempt=attempt,error=str(exc),upstream_seed=upstream_seed))
    if len(tasks)!=count:raise ValueError('Could not generate enough unique solvable tasks')
    return tasks,rejections
