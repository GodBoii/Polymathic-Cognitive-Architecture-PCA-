"""Generate masked object tracks and controlled interventions for the representation study."""
from itertools import product

import numpy as np

from scripts.intervention_world import transitions

PAIRS = np.array(list(product(range(4), repeat=2)))
HELD = np.array([1, 7, 8, 14])
TRAIN = np.setdiff1d(np.arange(16), HELD)


def signatures(seed):
    # Unnamed shared channels, rotated independently on each experimental seed.
    basis = np.linalg.qr(np.random.default_rng(seed+800).normal(size=(16, 3)))[0]
    return np.array([(x, y, .65*x*y) for x, y in product((-1., 1.), repeat=2)]) @ basis.T * 3


def scans(rng, types, codebook, target=False):
    shape = (*types.shape, 4, 16)
    noise = rng.normal(size=shape)
    x = codebook[types][..., None, :] + noise*(.85 if target else .65)
    x[rng.random(shape) < (.65 if target else .50)] = np.nan
    return x


def laws(target=False):
    table = []
    for a, b in PAIRS:
        group, surface = divmod(int(a), 2)
        gate, latch = divmod(int(b), 2)
        controls = []
        for boost, brace in product((0, 1), repeat=2):
            pickup = .94 if brace == (surface ^ target) else .22
            cross = .93 if boost == (group ^ gate ^ target) else .14
            spill = .76 if (group ^ latch ^ brace ^ target) else .045
            controls.append([pickup, cross, spill])
        table.append(controls)
    return np.array(table)


def training(seed, target, size):
    rng = np.random.default_rng(seed + (2000 if target else 1000))
    ids = rng.choice(TRAIN, size)
    x = scans(rng, PAIRS[ids], signatures(seed), target)
    actions = rng.integers(4, size=size)
    y = (rng.random((size, 3)) < laws(target)[ids, actions]).astype(int)
    return x, actions, y


def testing(seed, target, size, independent=False):
    rng = np.random.default_rng(seed + (6000 if independent else 4000 if target else 3000))
    ids = rng.integers(16, size=size) if independent else rng.choice(HELD, size)
    x = scans(rng, PAIRS[ids], signatures(seed), target)
    x[::2, 1] = np.nan
    return x, ids, rng.random((size, 3, 3)), rng.random((size, 5, 3))


def execute(rates, draws):
    state = 0
    for u in draws:
        state = transitions(tuple((u < rates).astype(int)))[state]
        if state == 3:
            return True
    return False
