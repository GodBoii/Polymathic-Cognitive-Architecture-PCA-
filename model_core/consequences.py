"""Learn deterministic successor states from observed sensor combinations."""
from itertools import product

import numpy as np


class Consequences:
    def __init__(self, signals, states):
        if signals < 1 or states < 2:
            raise ValueError("Supply sensor count and at least two states")
        self.patterns = np.array(list(product((0, 1), repeat=signals)))
        self.states = states
        # A missing observation makes no predicted progress.
        self.after = np.tile(np.arange(states), (len(self.patterns), 1))
        self.seen = np.zeros_like(self.after, dtype=bool)

    def observe(self, bits, successors):
        if (len(bits) != self.patterns.shape[1] or any(b not in (0, 1) for b in bits)
                or len(successors) != self.states or any(type(s) is not int or not 0 <= s < self.states
                                                        for s in successors)):
            raise ValueError("Invalid transition observation")
        index = sum(int(bit) << i for i, bit in enumerate(reversed(bits)))
        self.after[index] = successors
        self.seen[index] = True

    def values(self, forecasts, budget, goal):
        rates = np.asarray(forecasts)
        if (rates.ndim != 2 or rates.shape[1] != self.patterns.shape[1]
                or not ((rates >= 0) & (rates <= 1)).all()
                or not 0 <= goal < self.states or budget < 0):
            raise ValueError("Invalid forecasts or planning problem")
        rates = rates[:, None, :]
        probability = np.where(self.patterns, rates, 1-rates).prod(axis=2)
        # Independent sensors induce a transition matrix for each candidate setting.
        kernel = np.einsum("bp,psd->bsd", probability, np.eye(self.states)[self.after])
        value = np.zeros((len(rates), self.states))
        value[:, goal] = 1.
        for _ in range(budget):
            value = np.einsum("bsd,bd->bs", kernel, value)
            value[:, goal] = 1.
        return value
