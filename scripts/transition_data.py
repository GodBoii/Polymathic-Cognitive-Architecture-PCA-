"""Independent toy world for generating observations and checking proposed plans."""
import random

import torch

from model_core.learned_dynamics import OPS, event_tensor


def room_of(state, obj):
    for _ in range(len(state)):
        if obj >= len(state):
            break
        obj = state[obj]
    if obj < len(state):
        raise ValueError("Invalid simulator cycle")
    return obj


def simulate(state, hidden, action, success=True):
    """Ground truth transition used only for data collection and evaluation."""
    op, actor, item, target, risk = action
    op = OPS[op]
    size = len(state)
    out, flags = state.copy(), hidden.copy()
    if op == "unobserved" or (risk and not success):
        return out, flags
    if item < size:
        flags[item] = op == "hide"
    if op in ("place", "move", "give"):
        out[item] = target
    elif op == "walk":
        out[actor] = target
    elif op == "carry":
        out[actor] = target
        out[item] = actor
    elif op == "pick":
        out[item] = actor
    elif op in ("remove", "drop"):
        out[item] = room_of(state, item)
    elif op == "lose":
        out[item] = size + 4
    elif op != "hide":
        raise ValueError(op)
    return out, flags


def initial(rng, size):
    order = rng.sample(range(size), size)
    people, objects = order[:2], order[2:]
    state = [size+4]*size
    for actor in people:
        state[actor] = rng.randrange(size, size+5)
    for i, item in enumerate(objects):
        state[item] = rng.choice(people + objects[:i] + list(range(size, size+5)))
    return state, [rng.random() < .25 for _ in range(size)], people, objects


def choose(rng, state, people, objects, stochastic=False):
    size = len(state)
    unknown = size+4
    held = [x for x in objects if state[x] in people]
    nested = [x for x in objects if state[x] in objects]
    ops = ["move", "walk", "pick", "carry", "hide", "lose", "place", "unobserved"]
    if held:
        ops.extend(["drop", "give"])
    if nested:
        ops.append("remove")
    op = rng.choice(ops)
    actor = rng.choice(people)
    item = rng.choice(objects)
    target = unknown
    risk = False
    if op in ("move", "place"):
        legal = list(range(size, size+4))
        for candidate in objects:
            node = candidate
            while node < size and node != item:
                node = state[node]
            if node != item:
                legal.append(candidate)
        target = rng.choice(legal)
        if op == "place":
            actor = unknown
    elif op in ("walk", "carry"):
        target = rng.randrange(size, size+4)
        if op == "walk":
            item = unknown
    elif op in ("drop", "give"):
        item = rng.choice(held)
        actor = state[item]
        if op == "give":
            target = next(x for x in people if x != actor)
    elif op == "remove":
        item = rng.choice(nested)
        target = state[item]
    elif op == "unobserved":
        actor = item = unknown
    elif op == "pick":
        risk = stochastic and rng.random() < .5
    return event_tensor(op, actor, item, target, risk)


def collect(seed, episodes, length, size, stochastic=False):
    rng = random.Random(seed)
    series = []
    for _ in range(episodes):
        state, hidden, people, objects = initial(rng, size)
        episode = []
        for _ in range(length):
            action = choose(rng, state, people, objects, stochastic)
            success = not action[4] or rng.random() < .7
            updated, flags = simulate(state, hidden, action, success)
            episode.append((state, hidden, action, updated, flags))
            state, hidden = updated, flags
        series.append(episode)
    return tuple(
        torch.tensor([[row[i] for row in ep] for ep in series]) for i in range(5)
    )
