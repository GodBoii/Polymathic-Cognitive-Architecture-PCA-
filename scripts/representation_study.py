"""Learn concepts on one delivery bench and evaluate their reuse on a second bench."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.abstractions import Belief, Categories, fit_rules, pair_probabilities, partitions
from model_core.consequences import Consequences
from scripts.intervention_world import completion, transitions
from scripts.latent_world import PAIRS, execute, laws, signatures, testing, training

SEEDS = range(42, 48)
REPLICATION = range(48, 60)
N = 192
SOURCE = ("full", "two_inputs", "lookup", "single_view", "no_probe", "random_probe", "informed")
TARGET = SOURCE + ("frozen", "refit", "fresh", "shuffled")
BENCHES = {"source": SOURCE, "target": TARGET, "independent": ("full", "no_probe", "random_probe"),
           "target24": ("full", "refit", "fresh"), "target48": ("full", "refit", "fresh")}
FOLLOWUP = {b: ("full", "refit", "fresh", "random_concepts") for b in ("target24", "target48", "target")}


def infer(model, x):
    return model.infer(x.reshape(-1, *x.shape[2:])).reshape(len(x), 2, -1)


def lookup(k, pairs, actions, outcomes):
    counts = np.ones((k*k, 4, 3, 2))
    for (i, j), act, bits in zip(pairs, actions, outcomes):
        counts[i*k+j, act, np.arange(3), bits] += 1
    return counts[..., 1]/counts.sum(axis=-1)


def planner(outcomes):
    dynamics = Consequences(3, 4)
    for bits in np.unique(outcomes, axis=0):
        dynamics.observe(bits, transitions(tuple(bits)))
    return dynamics


def contrasts(p):
    return np.stack([p[2:]-p[:2], p[1::2]-p[::2]])


def evaluate(seed, target, mode, model, rates, dynamics, cases):
    x, ids, noise, draws = cases
    k = len(model.centers)
    if mode == "single_view":
        x = x[:, :, :1]
    pair_prior = pair_probabilities(model, x)
    values = dynamics.values(rates.reshape(-1, 3), 5, 3)[:, 0].reshape(-1, 4)
    # Only the evaluator uses the true channel prototypes and the physical laws.
    mapping = np.linalg.norm(model.centers[:, None]-signatures(seed), axis=2).argmin(axis=1)
    gate_ids = np.tile(mapping, k)
    truth = laws(target)
    scores = completion(truth)
    rng = np.random.default_rng(seed+5000)
    rows = []
    for i, actual in enumerate(ids):
        belief = Belief(rates, pair_prior[i])
        history = []
        if mode not in ("no_probe", "informed"):
            for u in noise[i]:
                action = int(rng.integers(4)) if mode == "random_probe" else belief.experiment()
                bits = (u < truth[actual, action]).astype(int)
                belief.observe(action, bits)
                history.append([action, *bits.tolist()])
        predicted = np.einsum("i,ijk->jk", belief.p, rates)
        choice = belief.decide(values)
        if mode == "informed":
            choice = int(scores[actual].argmax())
            predicted = truth[actual]
        done = execute(truth[actual, choice], draws[i])
        regret = scores[actual].max()-scores[actual, choice]
        effect = np.abs(contrasts(predicted)-contrasts(truth[actual])).mean()
        gate_mass = belief.p[gate_ids == PAIRS[actual, 1]].sum()
        relation = predicted[2, 1] > predicted[0, 1]
        correct = relation == (truth[actual, 2, 1] > truth[actual, 0, 1])
        rows.append([int(actual), choice, int(done), round(float(regret), 6),
                     round(float(effect), 6), int(correct),
                     None if mode == "informed" else round(float(gate_mass), 6), history])
    return rows


def random_concepts(k, concepts, seed):
    rng = np.random.default_rng(seed+7000)
    groups = partitions(k)
    chosen = set()
    for role in range(2):
        count = sum(r == role for r, _ in concepts)
        chosen.update((role, groups[j]) for j in rng.choice(len(groups), count, replace=False))
    return chosen


def run(seed, benches=BENCHES):
    source = training(seed, False, 768)
    model = Categories.fit(source[0][:160].reshape(-1, 4, 16), seed)
    k = len(model.centers)
    source_ids = infer(model, source[0]).argmax(-1)
    original, concepts, rules = fit_rules(k, source_ids, *source[1:])
    destination = training(seed, True, 96)
    for bench, modes in benches.items():
        target = bench != "source"
        count = {"target24": 24, "target48": 48}.get(bench, 96)
        x, actions, y = (tuple(v[:count] for v in destination) if target else source)
        cases = testing(seed, target, N, independent=bench == "independent")
        ids = infer(model, x).argmax(-1)
        full = fit_rules(k, ids, actions, y, concepts=concepts) if target else (original, concepts, rules)
        dynamics = planner(y)
        for mode in modes:
            encoder = model
            rates, _, explanation = full
            if mode == "two_inputs":
                rates, _, explanation = fit_rules(k, ids, actions, y, order=2,
                                                  concepts=concepts if target else None)
            elif mode == "lookup":
                rates, explanation = lookup(k, ids, actions, y), []
            elif mode == "frozen":
                rates, explanation = original, rules
            elif mode == "refit":
                rates, _, explanation = fit_rules(k, ids, actions, y)
            elif mode == "random_concepts":
                rates, _, explanation = fit_rules(k, ids, actions, y,
                                                   concepts=random_concepts(k, concepts, seed))
            elif mode == "fresh":
                encoder = Categories.fit(x.reshape(-1, 4, 16), seed)
                fresh = infer(encoder, x).argmax(-1)
                rates, _, explanation = fit_rules(len(encoder.centers), fresh, actions, y)
            elif mode == "shuffled":
                shuffled = np.random.default_rng(seed).permutation(y)
                rates, _, explanation = fit_rules(k, ids, actions, shuffled, concepts=concepts)
            elif mode == "informed":
                explanation = []
            rows = evaluate(seed, target, mode, encoder, rates, dynamics, cases)
            yield dict(seed=seed, bench=bench, mode=mode,
                       categories=len(encoder.centers), rules=explanation, trials=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("train/runs/representations.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (*SEEDS, *REPLICATION):
            for row in run(seed, BENCHES if seed in SEEDS else FOLLOWUP):
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            print(seed, flush=True)


if __name__ == "__main__":
    main()
