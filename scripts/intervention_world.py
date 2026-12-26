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


def deliver(setting, environment, draws):
    """Physical check of the probability calculation using legal PCA actions."""
    task = Task(("sam", "parcel"), 0, (2, 2), ((1, 1),), DOORS,
                ("plain", "metal" if setting[0] else "cloth"), len(draws))
    world = DeliveryWorld(task, 0, "certain")
    state = task.initial
    pickup, cross, spill = chances(setting, environment)
    trace = []
    for grip_draw, door_draw, spill_draw in draws:
        if state[0] == 3:
            state, _ = world(state, Action("drop", 1))
            trace.append("release")
            return state[1] == 3, trace
        if state[1] != 0:
            if grip_draw < pickup:
                state, _ = world(state, Action("pick", 1))
                trace.append("pickup")
            else:
                trace.append("miss")
        elif spill_draw < spill:
            state, _ = world(state, Action("drop", 1))
            trace.append("spill")
        elif door_draw < cross:
            state, _ = world(state, Action("walk", 1))
            trace.append("cross")
        else:
            trace.append("blocked")
    return False, trace
