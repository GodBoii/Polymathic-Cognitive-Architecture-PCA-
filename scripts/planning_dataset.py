"""Generate training tasks and shortest demonstrations by searching primitive actions."""
from collections import deque
import random

from model_core.hierarchical_planner import Action, Task, held, location, satisfied
from scripts.delivery_world import DOORS


def make_task(index, domain="ring"):
    rng = random.Random(index)
    # Vary positions, destinations, nesting depth and gripper materials.
    n = 7 if domain == "ring" else 9
    doors = {"ring": DOORS, "line": DOORS[:-1], "star": ((0, 1), (0, 2), (0, 3))}[domain]
    start, a, b = rng.sample(range(4), 3)
    pos = rng.randrange(4)
    parents = [n+pos, 3, 3, 4, n+start, 6, n+b]
    if n > 7:
        parents[4] = 7
        parents[6] = 8
        parents.extend([n+start, n+b])
    if rng.random() < .3:
        parents[2] = 4
    goals = [(1, a), (2, rng.choice([a, a, b])), (5, rng.choice([a, start]))]
    rng.shuffle(goals)
    order = rng.sample(range(n), n)
    grips = [rng.choice(("cloth", "metal", "plain")) for _ in range(n)]
    return Task(tuple(f"entity{k}" for k in order), order.index(0),
                tuple(order.index(parents[k]) if parents[k] < n else parents[k] for k in order),
                tuple((order.index(k), dest) for k, dest in goals), doors,
                tuple(grips[k] for k in order), 14 if domain == "ring" else 17)


def primitive_successors(task, state):
    """Legal primitives only. No goal ordering, ancestor selection or delivery template."""
    n = len(state)
    actor = task.actor
    here = state[actor]-n
    for a, b in task.doors:
        if here in (a, b):
            following = list(state)
            following[actor] = n + a+b-here
            yield Action("walk", a+b-here), tuple(following)
    cargo = held(task, state)
    if cargo is None:
        for i in range(n):
            if i != actor and location(state, i) == here:
                following = list(state)
                following[i] = actor
                yield Action("pick", i), tuple(following)
    else:
        following = list(state)
        following[cargo] = n+here
        yield Action("drop", cargo), tuple(following)


def demonstration(task):
    """Breadth-first shortest plan, segmented at releases after the search."""
    queue = deque([(task.initial, ())])
    visited = {task.initial}
    while queue:
        state, plan = queue.popleft()
        if len(satisfied(task, state)) == len(task.goals):
            segments, current = [], []
            for step in plan:
                current.append(step)
                if step.verb == "drop":
                    segments.append(tuple(current))
                    current = []
            return segments
        if len(plan) < task.budget:
            for action, after in primitive_successors(task, state):
                if after not in visited:
                    visited.add(after)
                    queue.append((after, plan+(action,)))
    return []
