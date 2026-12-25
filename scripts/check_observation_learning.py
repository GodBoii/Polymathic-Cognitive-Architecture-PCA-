"""Estimate source priors online while the environment reverses its distribution."""
import argparse
from dataclasses import replace
import json
import random
from pathlib import Path

import torch

from evaluate_planning import (load_dynamics, load_policy, PolicyRunner, make_task,
                               inspect_source, location, DeliveryWorld)


def stream(runner, seed, count):
    # Same latent room and action draw for all approaches within a row.
    rng = random.Random(130000 + seed)
    upper, lower = 4., 1.
    for i in range(count):
        task = make_task(60000+i)
        n = len(task.names)
        obj = task.goals[0][0]
        while task.initial[obj] < n:
            obj = task.initial[obj]
        state = list(task.initial)
        state[obj] = n+4
        task = replace(task, initial=tuple(state))
        pos = location(state, task.actor)
        low, high = sorted(((pos+1)%4, (pos-1)%4))
        target_probability = .8 if i < count//2 else .2
        actual = high if rng.random() < target_probability else low
        learned = upper / (upper+lower)
        observed = None
        for name, prob in (("fixed", .8), ("online", learned), ("informed", target_probability)):
            env = DeliveryWorld(task, 100000*seed+i)
            found, left, memory = inspect_source(task, env, {high:prob, low:1-prob},
                                                lambda room: room == actual)
            if found is None:
                success = False
            else:
                success = runner.execute(task, env, "adaptive", found, left, memory)["success"]
                if name == "online":
                    observed = location(found, obj)
            yield dict(seed=seed, episode=i, mode=name, true_high=target_probability,
                       estimated_high=prob, high=actual == high, actions=task.budget-left,
                       found=found is not None, success=success)
        # Only the inspection result is used to train the next belief.
        if observed is not None:
            upper = .9*upper + int(observed == high)
            lower = .9*lower + int(observed == low)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            model, skills, cutoff = load_policy(args.root/"learned_planning"/f"policy.{seed}.pt")
            dynamics = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            for row in stream(PolicyRunner(model, skills, dynamics, cutoff), seed, 200):
                print(json.dumps(row), file=log)
            print(seed, flush=True)


if __name__ == "__main__":
    main()
