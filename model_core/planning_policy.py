"""Shared scores for cargo/destination pairs, learned returns and compute allocation."""
from collections import Counter, deque
from functools import lru_cache
from itertools import groupby

import torch
from torch import nn

from model_core.hierarchical_planner import Action, chain, held, location, satisfied


@lru_cache(maxsize=512)
def route(doors, start, end):
    queue = deque([(start, ())])
    visited = {start}
    while queue:
        room, path = queue.popleft()
        if room == end:
            return path
        for a, b in doors:
            if room in (a, b) and a+b-room not in visited:
                visited.add(a+b-room)
                queue.append((a+b-room, path + (a+b-room,)))
    raise ValueError("Disconnected map")


def abstract(actions):
    """Remove instance IDs and compress consecutive walks into a variable-length route."""
    return tuple(verb for verb, _ in groupby(a.verb for a in actions))


def mine_skills(episodes, minimum=5):
    counts = Counter()
    for trajectory in episodes:
        for segment in trajectory:
            counts[abstract(segment)] += 1
            # Mine suffixes at each possible interruption, including arrival.
            for start in range(1, len(segment)):
                counts[abstract(segment[start:])] += 1
    return {pattern: count for pattern, count in counts.most_common() if count >= minimum}


def ground(pattern, task, state, cargo, dest):
    """Interpret a mined program. Walk to the selected cargo before pickup, then to its destination."""
    pos = location(state, task.actor)
    carrying = held(task, state)
    actions = []
    for verb in pattern:
        if verb == "walk":
            target = location(state, cargo) if carrying is None else dest
            if target == pos or target == 4:
                return None
            actions.extend(Action("walk", room) for room in route(task.doors, pos, target))
            pos = target
        elif verb == "pick":
            if carrying is not None or pos != location(state, cargo):
                return None
            carrying = cargo
            actions.append(Action("pick", cargo))
        elif verb == "drop":
            if carrying != cargo:
                return None
            carrying = None
            actions.append(Action("drop", cargo))
        else:
            raise ValueError("Invalid learned verb")
    return tuple(actions) if carrying is None and pos == dest and actions else None


def risk_key(task, action, pos, loaded):
    if action.verb == "pick":
        return "grip/" + task.grips[action.arg]
    if action.verb == "drop":
        return "release"
    lo, hi = sorted((pos, action.arg))
    return f"door/{lo}-{hi}/" + ("loaded" if loaded else "empty")


def risks(task, state, steps, memory):
    pos, loaded = location(state, task.actor), held(task, state) is not None
    rates = []
    for a in steps:
        rates.append(memory.rate(risk_key(task, a, pos, loaded)))
        if a.verb == "walk":
            pos = a.arg
        else:
            loaded = a.verb == "pick"
    return rates


def proposals(task, state, left, skills, memory):
    """Score all physically groundable object/room pairs, including irrelevant ones."""
    carried = held(task, state)
    done = satisfied(task, state)
    goals = [(i, room, chain(state, i), location(state, i)) for i, room in task.goals]
    here = location(state, task.actor)
    pairs, features = [], []
    for obj in range(len(state)):
        if obj == task.actor or (carried is not None and obj != carried):
            continue
        source = location(state, obj)
        if source == 4:
            continue
        members = [(i, room) for i, room, path, _ in goals if obj in path]
        for dest in range(4):
            if source == dest and carried is None:
                continue
            for pattern in skills:
                steps = ground(pattern, task, state, obj, dest)
                if steps:
                    break
            else:
                continue
            if len(steps) > left:
                continue
            rates = risks(task, state, steps, memory)
            others = [(i, room, pos) for i, room, path, pos in goals if obj not in path and i not in done]
            f = [len(members), sum(r == dest for _, r in members), sum(i in done for i, _ in members),
                 sum(i == obj for i, _ in members), len(others), len(done), int(carried is not None),
                 len(route(task.doors, here, source)), len(route(task.doors, source, dest)),
                 min((len(route(task.doors, dest, pos)) for _, _, pos in others if pos < 4), default=0),
                 sum(pos == dest for _, _, pos in others), sum(r == dest for _, r, _ in others),
                 len(steps), left/10, (left-len(steps))/10, min(rates), sum(1/p for p in rates),
                 memory.rate("grip/" + task.grips[obj])]
            pairs.append((obj, dest, steps))
            features.append(f)
    return pairs, features


class PlanningPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(18, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.proposal = nn.Linear(32, 1)
        self.value = nn.Linear(32, 1)
        self.gate = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        h = self.encoder(x)
        return self.proposal(h).squeeze(-1), self.value(h).squeeze(-1)


def load_policy(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = PlanningPolicy()
    model.load_state_dict(payload["state"])
    return model.eval(), payload["skills"], payload["threshold"]
