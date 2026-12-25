"""Test learned English-to-plan inference with changed costs and unavailable objects."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch

from plan_world import ROOMS, load_dynamics, load_reader, plan


def stories():
    rng = random.Random(4771)
    for i in range(128):
        home, moved, goal, other = rng.sample(ROOMS, 4)
        key, pouch, case, bag, alex, lee = rng.sample([f"name{j}" for j in range(30)], 6)
        facts = [f"{pouch} contains {key}", f"{pouch} is inside {case}",
                 f"{case} is in {home}", f"{bag} is in {other}"]
        rng.shuffle(facts)
        facts += [f"{lee} moves {case} to {moved}", f"{alex} enters the {moved}"]
        story = ". ".join(facts) + "."
        for price, expected in ((.18, case), (.42, pouch)):
            options = [(case, False, price), (pouch, True, 0.), (bag, False, 0.)]
            rng.shuffle(options)
            yield i, (story, alex, key, goal, options, [5]), (moved, home, expected, bag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            model = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            reader = load_reader(args.root/"dynamic"/f"event.{seed}.pt")
            stats = Counter()
            paired = {}
            for i, inputs, (moved, home, expected, bag) in stories():
                stats["questions"] += 1
                paired.setdefault(i, True)
                try:
                    result = plan(model, reader, *inputs)
                except ValueError:
                    stats["rejected"] += 1
                    paired[i] = False
                    continue
                checks = dict(current=result["current"] == moved, observer=result["observer"] == home,
                              optimal=result["decision"] == f"{inputs[1]} picks up {expected} and goes to the {inputs[3]}.",
                              unavailable=any(p["item"] == bag and not p["available"] for p in result["plans"]))
                stats.update(checks)
                paired[i] &= all(checks.values())
            row = dict(seed=seed, **stats, pairs=len(paired), pairs_passed=sum(paired.values()))
            print(json.dumps(row), file=out)
            print(row)


if __name__ == "__main__":
    main()
