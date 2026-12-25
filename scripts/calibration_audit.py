"""Compare neural uncertainty to identifiable pickup frequencies at unseen prices."""
import argparse
import json
import random
from pathlib import Path

import torch

from planning_tradeoffs import tasks, load_dynamics
from scripts.transition_data import collect


def observed_rate(seed):
    # Ignore trials in which both outcomes have identical parent targets.
    p, _, events, target, _ = collect(seed, 2048, 8, 6, stochastic=True)
    risky = events[:, :, 4].bool()
    _, actor, item, _, _ = events[risky].unbind(1)
    before = p[risky].gather(1, item[:, None]).flatten()
    after = target[risky].gather(1, item[:, None]).flatten()
    visible = before != actor
    return int(visible.sum()), float((after[visible] == actor[visible]).float().mean())


@torch.no_grad()
def audit(model, cases, rate):
    p, actions, query, goal, _, reward = [torch.tensor(x) for x in zip(*cases)]
    batch, size = p.shape
    p = p.repeat_interleave(4, 0)
    actions = actions.flatten(0, 1)
    mass = model.forecast(p, torch.zeros_like(p).bool(), actions, query.repeat_interleave(4), 0)
    pred = mass.gather(1, (goal-size).repeat_interleave(4)[:, None]).reshape(batch, 4)
    risky = actions[:, 0, 4].reshape(batch, 4).bool()
    calibrated = model.forecast(p, torch.zeros_like(p).bool(), actions, query.repeat_interleave(4), 0,
                                pickup_rate=rate)
    counted = calibrated.gather(1, (goal-size).repeat_interleave(4)[:, None]).reshape(batch, 4)
    rng = random.Random(7781)
    price = torch.tensor([rng.uniform(.1, .5) for _ in cases])
    costs = price[:, None] * (~risky)
    utility = reward - costs
    best, choice = utility.max(1)
    outcomes = torch.tensor([rng.random() < .7 for _ in cases], dtype=torch.float32)
    row = {"n": batch, "oracle": float(best.mean())}
    for method, estimates in (("learned", pred), ("counted", counted)):
        picked = (estimates-costs).argmax(1)
        actual = utility[torch.arange(batch), picked]
        error = estimates[reward == .7] - outcomes
        row[method] = dict(optimal=int((picked == choice).sum()), brier=float(error.square().mean()),
                           mean_regret=float((best-actual).mean()), expected_utility=float(actual.mean()))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("train/runs/averaged"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    scenarios = list(tasks(2048, seed=84128))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if any((args.output.parent/f"pickup.{s}.json").exists() for s in (42, 43, 44)):
        raise FileExistsError("Pick a new output directory to keep calibration data separate")
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            n, rate = observed_rate(seed)
            model = load_dynamics(args.models/f"model.{seed}.pt")
            row = dict(seed=seed, observable=n, rate=rate, **audit(model, scenarios, rate))
            print(json.dumps(row), file=out, flush=True)
            print(row)
            (args.output.parent/f"pickup.{seed}.json").write_text(
                json.dumps(dict(seed=seed, observable=n, rate=rate)) + "\n", encoding="utf8")
