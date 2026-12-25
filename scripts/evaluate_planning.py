"""Paired tests for imitation, value-guided rollouts, adaptive compute and hidden sources."""
import argparse
from dataclasses import replace
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.hierarchical_planner import Experience, Search, execute, location
from model_core.learned_dynamics import load_dynamics
from model_core.learned_planner import PolicyRunner, inspect_source
from model_core.planning_policy import load_policy
from scripts.delivery_world import DeliveryWorld
from scripts.planning_dataset import make_task

MODES = ("greedy", "primitive", "value", "no_value", "lookahead", "adaptive")


def run_case(runner, task, draw, compare_search):
    results = {}
    for mode in MODES:
        env = DeliveryWorld(task, draw)
        r = runner.execute(task, env, mode)
        d = r["decisions"]
        results[mode] = dict(success=r["success"], actions=r["steps"], calls=len(d),
                             simulated=r["explored"], value=d[0]["value"] if d else 0.)
    if compare_search:
        r = execute(Search(task, runner.dynamics, Experience()), DeliveryWorld(task, draw))
        results["search"] = dict(success=r["success"], actions=r["steps"], expanded=r["expanded"])
    return results


def hidden_case(runner, task, draw, i, shift=False):
    # Hide the outermost container. Use the same prior across both conditions.
    obj = task.goals[0][0]
    while task.initial[obj] < len(task.names):
        obj = task.initial[obj]
    masked = list(task.initial)
    masked[obj] = len(masked)+4
    here = location(task.initial, task.actor)
    # Both candidates are adjacent, equally far from the courier.
    low, high = sorted(((here+1)%4, (here-1)%4))
    actual = low if (i % 5 == 0) != shift else high
    task = replace(task, initial=tuple(masked), budget=14)
    results = {}
    for mode in ("nearest", "belief"):
        env = DeliveryWorld(task, draw)
        prior = {high:.8, low:.2}
        found, left, memory = inspect_source(task, env, prior,
                                            lambda room: room == actual, mode)
        steps = task.budget-left
        success = False
        if found is not None:
            assert location(found, obj) == actual
            result = runner.execute(task, env, "adaptive", found, left, memory)
            success = result["success"]
        results[mode] = dict(inspections=steps, found=found is not None, success=success, guessed=high == actual)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--search-count", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.count <= 1000 or not 0 <= args.search_count <= args.count:
        parser.error("Use at most 1000 cases per domain and a valid search subset")
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            model, skills, cutoff = load_policy(args.root/"learned_planning"/f"policy.{seed}.pt")
            dynamics = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            runner = PolicyRunner(model, skills, dynamics, cutoff)
            for k, domain in enumerate(("ring", "line", "star", "hidden", "prior_shift")):
                rows = []
                for i in range(args.count):
                    task = make_task(80000+1000*k+i, domain if domain not in ("hidden","prior_shift") else "ring")
                    draw = seed*100000+80000+1000*k+i
                    if domain in ("hidden", "prior_shift"):
                        results = hidden_case(runner, task, draw, i, domain == "prior_shift")
                    else:
                        results = run_case(runner, task, draw, i < args.search_count)
                    rows.append(dict(seed=seed, domain=domain, index=i, results=results))
                if domain not in ("hidden", "prior_shift"):
                    # Random routing at the same number of full-rollout missions.
                    spent = sum(r["results"]["adaptive"]["simulated"] > 0 for r in rows)
                    random_ids = random.Random(7000+seed+k).sample(range(len(rows)), spent)
                    for row in rows:
                        stats = row["results"]
                        chosen = "lookahead" if row["index"] in random_ids else "greedy"
                        stats["random"] = stats[chosen]
                for row in rows:
                    print(json.dumps(row), file=log)
                log.flush()
                print(seed, domain, {m: sum(r["results"][m]["success"] for r in rows
                                          if m in r["results"]) for m in rows[0]["results"]}, flush=True)


if __name__ == "__main__":
    main()
