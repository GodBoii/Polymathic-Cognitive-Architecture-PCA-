"""Independent delivery simulator and repeatable mission generator."""
import random
from collections import Counter

from model_core.hierarchical_planner import Task, held, context_key
from scripts.transition_data import room_of


DOORS = ((0, 1), (1, 2), (2, 3), (0, 3))


def mission(index, layout="mixed", budget=11):
    rng = random.Random(17000 + index)
    names = ["sam", "coin", "key", "pouch", "case", "book", "crate"]
    # The courier starts at a different corner from the two nested items.
    # Coin and key share a destination. Book needs independent transport.
    source, target = 0, 2
    book, library = rng.choice([(1, 3), (3, 1), (1, 2), (3, 2)])
    if layout == "bundle":
        book, library = 0, 2
    if layout == "split":
        book, library = 0, 1
    state = [7 + rng.choice([0, 1, 3]), 3, 3, 4, 7+source, 6, 7+book]
    goals = [(1, target), (2, target if layout != "split" else 3), (5, library)]
    if layout == "bundle":
        state[6] = 4
    roles = ["plain", "plain", "plain", "cloth", "metal", "plain", "metal"]
    order = list(range(7))
    rng.shuffle(order)
    def rename(i):
        return order.index(i) if i < 7 else i
    return Task(tuple(names[i] for i in order), rename(0), tuple(rename(state[i]) for i in order),
                tuple((rename(i), r) for i, r in goals), DOORS, tuple(roles[i] for i in order), budget)


def reliability(key, regime):
    if key == "release" or regime == "certain":
        return 1.
    if regime not in ("normal", "reversed", "grips_only", "doors_only"):
        raise ValueError("Unknown regime")
    if key.startswith("grip"):
        swapped = regime in ("reversed", "grips_only")
        if key == "grip/plain":
            return .90
        return .96 if (key == "grip/metal") == swapped else .35
    if key.endswith("empty"):
        return .96
    north = key.split("/")[1] in ("0-1", "1-2")
    swapped = regime in ("reversed", "doors_only")
    return .94 if north == swapped else .48


class DeliveryWorld:
    def __init__(self, task, seed, regime="normal", jam=None):
        self.task, self.seed, self.regime = task, seed, regime
        self.jam = jam
        self.attempts = Counter()

    def __call__(self, state, action):
        task = self.task
        n = len(state)
        actor = task.actor
        here = room_of(state, actor)-n
        cargo = held(task, state)
        arg = action.arg
        if action.verb == "walk":
            if (here, arg) not in task.doors and (arg, here) not in task.doors:
                raise ValueError("Not a neighboring room")
        elif action.verb == "pick":
            if cargo is not None or actor == arg or room_of(state, arg)-n != here:
                raise ValueError("Illegal pickup")
        elif action.verb == "drop":
            if cargo != arg:
                raise ValueError("Illegal release")
        else:
            raise ValueError("Unsupported primitive")
        key = context_key(task, state, action)
        # Common random numbers per context and attempt make policy comparisons paired.
        draw = random.Random(f"{self.seed}:{key}:{self.attempts[key]}").random()
        self.attempts[key] += 1
        if key == self.jam or draw >= reliability(key, self.regime):
            return state, False
        after = list(state)
        if action.verb == "walk":
            after[actor] = n + arg
        elif action.verb == "pick":
            after[arg] = actor
        else:
            after[arg] = n + here
        return tuple(after), True
