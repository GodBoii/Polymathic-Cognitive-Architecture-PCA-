"""Controlled delivery experiments. The hidden mechanisms are available only to the simulator."""
from itertools import product
from functools import lru_cache

import numpy as np

from model_core.hierarchical_planner import Action, Task
from scripts.delivery_world import DeliveryWorld, DOORS

INPUTS = ("metal", "heavy", "wet", "tag", "boost", "brace")
OUTPUTS = ("pickup", "cross", "spill")
SETTINGS = tuple(product((0, 1), repeat=len(INPUTS)))
HELD = (0, 7, 10, 13)
TRAIN = tuple(i for i in range(len(SETTINGS)) if i//4 not in HELD)
PASSIVE = tuple(i for i in TRAIN if SETTINGS[i][3] == SETTINGS[i][0]
                and SETTINGS[i][4] == SETTINGS[i][2])


def chances(setting, environment):
    metal, heavy, wet, _, boost, brace = setting
    # Each mechanism can change independently. Tag is deliberately inert.
    pickup = (.94 if boost == metal else .20,
              .90 if boost != metal else .12,
              .93 if brace == heavy else .16)
    cross = (.17 if wet and not brace else .96,
             .19 if heavy and not boost else .92,
             .89 if boost != wet else .15)
    spill = (.78 if heavy and not brace else .04,
             .86 if boost and wet else .05,
             .72 if metal != brace else .03)
    return pickup[environment[0]], cross[environment[1]], spill[environment[2]]


@lru_cache(None)
def truth(environment):
    return np.array([chances(setting, environment) for setting in SETTINGS])


def completion(rates, budget=5):
    """Probability of releasing cargo at the destination within the turn budget."""
    pickup, cross, spill = np.moveaxis(np.asarray(rates), -1, 0)
    empty, loaded, arrived = 0., 0., 0.
    for _ in range(budget):
        empty, loaded, arrived = ((1-pickup)*empty + pickup*loaded,
                                  spill*empty + (1-spill)*(cross*arrived+(1-cross)*loaded), 1.)
    return empty


@lru_cache(None)
def transitions(bits):
    """Run one instrumented turn from each possible starting state."""
    pickup, cross, spill = bits
    task = Task(("sam", "parcel"), 0, (2, 2), ((1, 1),), DOORS,
                ("plain", "plain"), 5)
    world = DeliveryWorld(task, 0, "certain")
    states = (task.initial, (2, 0), (3, 0), (3, 3))
    actions = (Action("pick", 1) if pickup else None,
               Action("drop", 1) if spill else Action("walk", 1) if cross else None,
               Action("drop", 1), None)
    return tuple(states.index(world(s, a)[0]) if a else i
                 for i, (s, a) in enumerate(zip(states, actions)))


def deliver(setting, environment, draws):
    """Simulate a previously unseen delivery using legal PCA actions."""
    state = 0
    rates = chances(setting, environment)
    trace = []
    labels = (("miss", "pickup"), ("spill", "blocked", "cross"), (None, None, None, "release"))
    for draw in draws:
        bits = tuple(int(u < p) for u, p in zip(draw, rates))
        after = transitions(bits)[state]
        trace.append(labels[state][after])
        state = after
        if state == 3:
            return True, trace
    return False, trace
