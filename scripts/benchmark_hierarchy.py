"""Paired evaluation of subgoals, replanning, persistent memory and regime changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.hierarchical_planner import Experience, Search, execute
from model_core.learned_dynamics import load_dynamics
from scripts.delivery_world import DeliveryWorld, mission
from scripts.transition_data import room_of


def check(task, outcome):
    end = outcome["final"]
    reached = 0
    for item, room in task.goals:
        node = item
        while node < len(end) and node != task.actor:
            node = end[node]
        reached += node != task.actor and room_of(end, item) == len(end)+room
    assert outcome["success"] == (reached == len(task.goals))
    assert outcome["steps"] <= task.budget
    for step in outcome["trace"]:
        if step["worked"] and step["predicted"] != step["observed"]:
            raise AssertionError("Dynamics error on a successful simulator step")
    return reached


def evaluate(seed, model, count):
    policies = ("individual", "blind", "stop", "fresh", "strategies", "counts", "memory", "discount")
    memories = {p: Experience() for p in policies}
    for i in range(count):
        # Within each 24-mission block, balance the three layout types.
        layout = ("mixed", "bundle", "split")[i % 3]
        budget = {"mixed": 11, "bundle": 8, "split": 14}[layout]
        task = mission(50000 + i, layout, budget)
        draw = 100000*seed+i
        regime = "normal" if i < count//2 else "reversed"
        block = i * 4 // count
        shared = Search(task, model, Experience())
        for policy in policies:
            mem = memories[policy]
            if policy in ("individual", "blind", "stop", "fresh"):
                mem = Experience()
            if policy == "counts":
                mem.strategies.clear()
            if policy == "strategies":
                mem.counts.clear()
            if policy == "discount":
                mem.discount(.85)
            search = Search(task, model, mem, bundle=policy != "individual", blind=policy == "blind")
            # Cache network predictions across policies, never outcomes or values.
            search.transitions = shared.transitions
            result = execute(search, DeliveryWorld(task, draw, regime), repair=policy != "stop")
            goals = check(task, result)
            yield dict(seed=seed, episode=i, layout=layout, regime=regime, block=block, policy=policy,
                       goals=goals, **{k: result[k] for k in ("success", "steps", "failures", "repairs",
                                                           "switched", "recalled", "expanded")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("train/runs/averaged"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=96)
    args = parser.parse_args()
    if args.episodes < 12 or args.episodes % 12:
        parser.error("Use a positive multiple of 12 episodes")
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            model = load_dynamics(args.models/f"model.{seed}.pt")
            totals = Counter()
            for row in evaluate(seed, model, args.episodes):
                totals[row["policy"]] += int(row["success"])
                print(json.dumps(row), file=log)
                if row["policy"] == "discount" and row["episode"] % 12 == 11:
                    log.flush()
                    print(seed, row["episode"]+1, dict(totals), flush=True)


if __name__ == "__main__":
    main()
