"""Domain-independent positive STRIPS transitions and exact graph distances."""
from dataclasses import dataclass
from collections import deque

@dataclass(frozen=True)
class Action:
    name: str
    pre: frozenset[str]
    add: frozenset[str]
    delete: frozenset[str]

    def apply(self, state):
        if not self.pre <= state:
            raise ValueError(f'Inapplicable action: {self.name}')
        return (state - self.delete) | self.add


def trajectory(initial, plan, actions):
    index = {a.name: a for a in actions}
    states = [initial]
    for name in plan:
        states.append(index[name].apply(states[-1]))
    return states


def reverse_bfs(initial, goal, actions, max_states=100000):
    """Enumerate reachable graph, reverse edges, then multi-source goal BFS.

    Explicit edges avoid assuming actions are reversible. Unit action costs only.
    Abort rather than return incomplete distances when the graph exceeds the cap.
    """
    reverse = {initial: []}
    queue = deque([initial])
    while queue:
        state = queue.popleft()
        for action in actions:
            if action.pre <= state:
                nxt = action.apply(state)
                if nxt not in reverse:
                    if len(reverse) >= max_states:
                        raise ValueError('Reverse BFS state limit exceeded')
                    reverse[nxt] = []
                    queue.append(nxt)
                reverse[nxt].append(state)
    distances = {s: 0 for s in reverse if goal <= s}
    queue = deque(distances)
    while queue:
        state = queue.popleft()
        for predecessor in reverse[state]:
            if predecessor not in distances:
                distances[predecessor] = distances[state] + 1
                queue.append(predecessor)
    return distances
