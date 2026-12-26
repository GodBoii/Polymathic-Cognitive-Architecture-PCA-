"""Learn categories from incomplete tracked observations and abstractions from interventions."""
from itertools import combinations, product

import numpy as np

from model_core.causal_discovery import Designs, Mechanism, normalized


def observations(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1 or np.isinf(x).any():
        raise ValueError("Expected tracks by frames by channels with NaN for missing readings")
    return x


class Categories:
    """Masked spherical Gaussian mixture with a shared variance and uniform class prior."""
    def __init__(self, centers, variance):
        self.centers = np.asarray(centers, dtype=float)
        if (self.centers.ndim != 2 or min(self.centers.shape) < 1
                or not np.isfinite(self.centers).all() or not 0 < variance < np.inf):
            raise ValueError("Invalid category parameters")
        self.variance = variance

    def scores(self, tracks):
        x = observations(tracks)
        if x.shape[2] != self.centers.shape[1]:
            raise ValueError("Sensor channel count changed")
        delta = np.nan_to_num(x[:, None]-self.centers[None, :, None])
        return -.5*(delta**2).sum(axis=(2, 3))/self.variance

    def infer(self, tracks):
        scores = self.scores(tracks)
        return np.exp(scores-np.logaddexp.reduce(scores, axis=1, keepdims=True))

    @classmethod
    def fit(cls, tracks, seed, limit=6):
        x = observations(tracks)
        observed = ~np.isnan(x)
        if not 1 <= limit <= len(x) or not observed.any(axis=(0, 1)).all():
            raise ValueError("Need observations for each channel and enough tracks")
        count = observed.sum(axis=1)
        total = np.nansum(x, axis=1)
        means = total/count.clip(min=1)
        rng = np.random.default_rng(seed)
        best = None
        for k in range(1, limit+1):
            for _ in range(3):
                centers = [means[rng.integers(len(means))]]
                while len(centers) < k:
                    distance = ((means[:, None]-centers)**2).sum(axis=2).min(axis=1)
                    centers.append(means[rng.choice(len(means), p=distance/distance.sum()
                                                    if distance.sum() else None)])
                model = cls(np.array(centers), 1.)
                for _ in range(16):
                    weights = model.infer(x).T
                    sums = weights @ total
                    counts = weights @ count
                    centers = sums/counts.clip(min=1e-10)
                    residual = np.nansum(x*x) - (centers*sums).sum()
                    model = cls(centers, max(1e-5, residual/observed.sum()))
                ll = (np.logaddexp.reduce(model.scores(x), axis=1)-np.log(k)).sum()
                ll -= .5*observed.sum()*np.log(2*np.pi*model.variance)
                bic = (k*x.shape[2]+1)*np.log(len(x))-2*ll
                if best is None or bic < best[0]:
                    best = bic, model
        return best[1]


def partitions(k):
    """All nonconstant binary concepts, counting complementary labels once."""
    if not 1 <= k <= 6:
        raise ValueError("Use one to six categories for exhaustive partition search")
    return [subset for size in range(1, k) for subset in combinations(range(1, k), size)]


def design(k, order, concepts=None):
    if order not in (1, 2, 3):
        raise ValueError("Choose interaction order one through three")
    groups = partitions(k)
    columns = [(role, group) for role in range(2) for group in groups]
    if concepts is not None:
        if not set(concepts).issubset(columns):
            raise ValueError("Unknown concept")
        columns = [col for col in columns if col in concepts]
    names = [f"object{role} in {group}" for role, group in columns]
    rows = []
    for a, b, u, v in product(range(k), range(k), range(2), range(2)):
        rows.append([int((a, b)[role] in subset) for role, subset in columns]+[u, v])
    d = Designs([*names, "boost", "brace"], rows, min(order, len(names)+2))
    return d, columns


def fit_rules(k, pairs, actions, outcomes, order=3, concepts=None):
    """Exact batch equivalent of the discovery engine's sequential Beta updates."""
    pairs, actions, y = map(np.asarray, (pairs, actions, outcomes))
    if (not len(pairs) or pairs.shape != (len(y), 2) or actions.shape != (len(y),)
            or pairs.dtype.kind not in "iu" or actions.dtype.kind not in "iu"
            or pairs.min() < 0 or pairs.max() >= k or actions.min() < 0 or actions.max() >= 4
            or y.shape != (len(pairs), 3) or not np.isin(y, (0, 1)).all()):
        raise ValueError("Invalid training pairs, actions or sensor outcomes")
    d, columns = design(k, order, concepts)
    ids = (pairs[:, 0]*k+pairs[:, 1])*4+actions
    totals = np.bincount(ids, minlength=k*k*4)
    log_factorial = np.r_[0., np.cumsum(np.log(np.arange(1, len(ids)+2)))]
    predictions, selected, rules = [], set(), []
    for target in y.T:
        model = Mechanism(d)
        positive = np.bincount(ids, weights=target, minlength=k*k*4)
        for bit, weights in enumerate((totals-positive, positive)):
            np.add.at(model.counts[:, :, bit], (d.rows[:, None], d.cells), weights)
        failures, wins = (model.counts-1).astype(int).transpose(2, 0, 1)
        model.scores += (log_factorial[wins]+log_factorial[failures]
                         -log_factorial[wins+failures+1]).sum(axis=1)
        top = d.parents[int(model.scores.argmax())]
        selected.update(columns[j] for j in top if j < len(columns))
        rules.append([d.names[j] for j in top])
        predictions.append(normalized(model.scores) @ model.predictions()[0])
    return np.column_stack(predictions).reshape(k*k, 4, 3), selected, rules


PATTERNS = np.array(list(product((0, 1), repeat=3)))


class Belief:
    """Remember an uncertain object pair and update it using controlled action feedback."""
    def __init__(self, rates, probabilities):
        self.rates = np.asarray(rates)
        self.p = np.asarray(probabilities, dtype=float)
        if (self.p.ndim != 1 or not np.isclose(self.p.sum(), 1) or (self.p < 0).any()
                or self.rates.shape != (len(self.p), 4, 3)
                or not ((self.rates > 0) & (self.rates < 1)).all()):
            raise ValueError("Invalid pair belief or conditional probabilities")
        self.likelihood = np.where(PATTERNS, self.rates[:, :, None], 1-self.rates[:, :, None]).prod(-1)

    def experiment(self):
        joint = self.p[:, None, None]*self.likelihood
        gain = (joint*np.log(self.likelihood/joint.sum(axis=0))).sum(axis=(0, 2))
        return int(gain.argmax())

    def observe(self, action, bits):
        if (not isinstance(action, (int, np.integer)) or not 0 <= action < 4
                or np.shape(bits) != (3,) or not np.isin(bits, (0, 1)).all()):
            raise ValueError("Invalid control or evidence")
        self.p = self.p*self.likelihood[:, action, int(np.dot(bits, [4, 2, 1]))]
        self.p /= self.p.sum()

    def decide(self, values):
        return int((self.p @ values).argmax())


def pair_probabilities(model, scans):
    """Keep both object identities uncertain until intervention evidence arrives."""
    if scans.ndim != 4 or scans.shape[1] != 2:
        raise ValueError("Expected pairs of tracked objects")
    prior = model.infer(scans.reshape(-1, *scans.shape[2:])).reshape(len(scans), 2, -1)
    return (prior[:, 0, :, None]*prior[:, 1, None, :]).reshape(len(scans), -1)
