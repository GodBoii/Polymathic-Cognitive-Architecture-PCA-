"""Run intervention, context reuse and causal effect controls with shared random draws."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.causal_discovery import Designs, Discovery
from scripts.intervention_world import (HELD, INPUTS, OUTPUTS, PASSIVE, SETTINGS, TRAIN,
                                        completion, deliver, truth)

SCHEDULES = {
    "stable": ("000",)*10,
    "joint": ("000", "000", "111", "111", "222", "222", "000", "000", "111", "111"),
    "partial": ("111", "111", "211", "201", "202", "102", "112", "111", "000", "111"),
}
MODES = ("active", "random", "passive", "pool", "replace")
TEST = np.array([4*h+k for h in HELD for k in range(4)])
DESIGN = Designs(INPUTS, SETTINGS)
BATCH = 32


def effects(rates):
    # Pair settings that differ in exactly one controllable input.
    cube = rates.reshape((len(HELD), 2, 2, len(OUTPUTS)))
    return np.stack([np.diff(cube, axis=i).reshape(-1, len(OUTPUTS)) for i in (1, 2)])


def parents(rates):
    result = {k: [] for k in OUTPUTS}
    for j, name in enumerate(INPUTS):
        delta = np.diff(rates.reshape((2,)*len(INPUTS)+(-1,)), axis=j)
        for i, output in enumerate(OUTPUTS):
            if np.any(delta[..., i]):
                result[output].append(name)
    return result


def assess(predicted, env, draws):
    actual = truth(env)
    p, q = predicted[TEST], actual[TEST]
    score = completion(q).reshape(-1, 4)
    chosen = completion(p).reshape(-1, 4).argmax(axis=1)
    successes = oracle = 0
    for h, choice, best, trials in zip(HELD, chosen, score.argmax(axis=1), draws):
        for trial in trials:
            successes += int(deliver(SETTINGS[h*4+choice], env, trial)[0])
            oracle += int(deliver(SETTINGS[h*4+best], env, trial)[0])
    return dict(mse=round(float(np.mean((p-q)**2)), 7),
                effect=round(float(np.mean(abs(effects(p)-effects(q)))), 7),
                regret=round(float(np.mean(score.max(axis=1)-score[np.arange(len(HELD)), chosen])), 7),
                success=successes, oracle=oracle, choices=chosen.tolist(),
                predictions=p.round(6).tolist())


def stream(seed, schedule, mode):
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed+1000)
    strategy = mode if mode in ("pool", "replace") else "archive"
    agent = Discovery(DESIGN, OUTPUTS, strategy)
    for block, code in enumerate(SCHEDULES[schedule]):
        env = tuple(map(int, code))
        actual = truth(env)
        trials = []
        for uniforms in noise.random((BATCH, 3)):
            if mode in ("random", "passive"):
                index = int(rng.choice(PASSIVE if mode == "passive" else TRAIN))
            else:
                index = agent.choose(TRAIN, rng)
            bits = (uniforms < actual[index]).astype(int).tolist()
            agent.observe(index, bits)
            trials.append([index, *bits])
        report = agent.consolidate()
        draws = noise.random((len(HELD), 4, 5, 3))
        metrics = assess(agent.predict_current(), env, draws)
        yield dict(seed=seed, schedule=schedule, mode=mode, block=block, report=report,
                   trials=trials, **metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("train/runs/discovery.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        for seed in range(42, 48):
            for schedule in SCHEDULES:
                for mode in MODES:
                    for row in stream(seed, schedule, mode):
                        print(json.dumps(row, separators=(",", ":")), file=out)
            print(seed, flush=True)


if __name__ == "__main__":
    main()
