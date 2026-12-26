"""Bayesian structure learning for binary interventions and independent binary outcomes."""
from copy import deepcopy
from itertools import combinations

import numpy as np


def normalized(log_scores):
    weights = np.exp(log_scores-log_scores.max())
    return weights/weights.sum()


def entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


class Designs:
    """Enumerate sparse parent sets and the assignment cell for every experiment."""
    def __init__(self, names, settings, max_parents=None):
        self.names = tuple(names)
        if max_parents is None:
            max_parents = min(2, len(self.names))
        if (not self.names or len(set(self.names)) != len(self.names) or type(max_parents) is not int
                or not 0 <= max_parents <= len(names)):
            raise ValueError("Use distinct inputs and a valid parent limit")
        x = np.asarray(settings)
        if (x.ndim != 2 or not len(x) or x.shape[1] != len(names)
                or not np.isin(x, [0, 1]).all()):
            raise ValueError("Expected a binary design matrix")
        self.parents = [subset for k in range(max_parents+1)
                        for subset in combinations(range(len(names)), k)]
        self.cells = np.array([x[:, s] @ (2**np.arange(len(s))) for s in self.parents], dtype=int)
        self.width = 2**max_parents
        self.rows = np.arange(len(self.parents))
        self.log_prior = np.array([-len(s)*np.log(2.) for s in self.parents])


class Mechanism:
    """One possible environment for one output, averaging over competing parent sets."""
    def __init__(self, designs):
        self.d = designs
        self.counts = np.ones((len(designs.parents), designs.width, 2))
        self.scores = designs.log_prior.copy()

    def fork(self):
        other = Mechanism(self.d)
        other.counts = self.counts.copy()
        other.scores = self.scores.copy()
        return other

    def predictions(self):
        n = self.counts.sum(axis=2)
        return (self.counts[:, :, 1]/n)[self.d.rows[:, None], self.d.cells], n

    def observe(self, index, bit):
        cells = self.d.cells[:, index]
        pairs = self.counts[self.d.rows, cells]
        likelihood = pairs[:, bit]/pairs.sum(axis=1)
        evidence = normalized(self.scores) @ likelihood
        self.scores += np.log(likelihood)
        self.counts[self.d.rows, cells, bit] += 1
        return np.log(evidence)


class Discovery:
    """Compare archived, current and fresh explanations using sequential evidence."""
    def __init__(self, designs, outputs, strategy="archive"):
        if (strategy not in ("archive", "replace", "pool") or not outputs
                or len(set(outputs)) != len(outputs)):
            raise ValueError("Unknown strategy or empty output set")
        self.d = designs
        self.outputs = tuple(outputs)
        self.strategy = strategy
        self.banks = [[] for _ in outputs]
        self.current = [None for _ in outputs]
        self._start()

    def _start(self):
        self.candidates = []
        self.weights = []
        self.samples = 0
        for bank, active in zip(self.banks, self.current):
            models = [m.fork() for m in bank]
            if not bank or self.strategy != "pool":
                models.append(Mechanism(self.d))
            prior = np.ones(len(models))
            if len(models) > 1:
                prior[-1] = .1
                prior[active] = .9 if len(bank) == 1 else .8
                for i in range(len(bank)):
                    if i != active:
                        prior[i] = .1/(len(bank)-1)
            self.candidates.append(models)
            self.weights.append(np.log(prior))

    def forecast(self):
        predictions, utility = [], np.zeros(self.d.cells.shape[1])
        for models, scores in zip(self.candidates, self.weights):
            avg = np.zeros_like(utility)
            conditional = np.zeros_like(utility)
            for model, probability in zip(models, normalized(scores)):
                p, counts = model.predictions()
                weights = probability*normalized(model.scores)
                avg += weights @ p
                # Disagreement between explanations plus a bonus for sparse cells.
                n = counts[self.d.rows[:, None], self.d.cells]
                conditional += weights @ (entropy(p) - .5/(n+1))
            predictions.append(avg)
            utility += entropy(avg)-conditional
        return np.array(predictions).T, utility

    def choose(self, allowed, rng):
        ids = np.asarray(allowed)
        if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= self.d.cells.shape[1]):
            raise ValueError("Invalid experiment indices")
        utility = self.forecast()[1][ids]
        return int(rng.choice(ids[np.isclose(utility, utility.max())]))

    def observe(self, index, outcomes):
        if (not isinstance(index, (int, np.integer)) or not 0 <= index < self.d.cells.shape[1]
                or len(outcomes) != len(self.outputs) or any(y not in (0, 1) for y in outcomes)):
            raise ValueError("Invalid experiment or outcome")
        for models, scores, bit in zip(self.candidates, self.weights, outcomes):
            for i, model in enumerate(models):
                scores[i] += model.observe(index, int(bit))
        self.samples += 1

    def consolidate(self):
        if not self.samples:
            raise ValueError("Cannot consolidate an empty batch")
        report = {}
        for j, name in enumerate(self.outputs):
            bank = self.banks[j]
            best = int(self.weights[j].argmax())
            model = self.candidates[j][best]
            probability = float(normalized(self.weights[j])[best])
            if best == len(bank):
                event = "new"
                if bank and self.strategy == "replace":
                    bank.clear()
                    best = 0
                bank.append(model)
            else:
                event = "revise" if best == self.current[j] else "recall"
                bank[best] = model
            self.current[j] = best
            parent = int(model.scores.argmax())
            report[name] = dict(event=event, slot=best, confidence=round(probability, 5),
                                parents=[self.d.names[k] for k in self.d.parents[parent]],
                                support=round(float(normalized(model.scores)[parent]), 5))
        self._start()
        return report

    def predict_current(self):
        if self.samples or None in self.current:
            raise ValueError("Consolidate the latest observations first")
        models = [bank[i] for bank, i in zip(self.banks, self.current)]
        return np.column_stack([normalized(m.scores) @ m.predictions()[0] for m in models])

    def log_evidence(self):
        """Marginal log likelihood since the last review, summed over outputs."""
        return sum(float(np.logaddexp.reduce(scores)) for scores in self.weights)


def review_switch(start, fitted, trials, stride=4):
    """Test one shared change point against an uninterrupted batch, without future labels."""
    if start.samples or len(trials) != fitted.samples or stride < 1:
        raise ValueError("Expected an initial snapshot and its full batch")
    cuts = range(stride, len(trials)-stride+1, stride)
    best = fitted.log_evidence()
    winner, boundary = fitted, None
    prefix = deepcopy(start)
    for cut in cuts:
        for index, bits in trials[cut-stride:cut]:
            prefix.observe(index, bits)
        # Prior odds of any split are 1:4, divided equally across candidate cuts.
        score = prefix.log_evidence() - np.log(4*len(cuts))
        suffix = deepcopy(prefix)
        suffix.consolidate()
        for index, bits in trials[cut:]:
            suffix.observe(index, bits)
        score += suffix.log_evidence()
        if score > best:
            best, winner, boundary = score, suffix, cut
    return winner, boundary
