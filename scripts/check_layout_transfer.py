"""Audit overlap and evaluate held-out layouts, ignoring names, materials and ID order."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_planning import load_dynamics, load_policy, PolicyRunner, run_case, make_task


def signature(task, materials=False):
    """Canonical rooted forest, preserving numbered rooms and exchangeable sibling symmetry."""
    goals = dict(task.goals)
    n = len(task.names)

    def subtree(i):
        return (i == task.actor, goals.get(i, -1), task.grips[i] if materials else "",
                tuple(sorted(subtree(j) for j, parent in enumerate(task.initial) if parent == i)))

    return tuple(tuple(sorted(subtree(j) for j, parent in enumerate(task.initial) if parent == room))
                 for room in range(n, n+4))


def signatures(start, count, materials=False):
    return {signature(make_task(i), materials) for i in range(start, start+count)}


def audit(materials):
    seen = signatures(1000, 400, materials)
    gate1 = signatures(20000, 300, materials)
    gate2 = signatures(30000, 600, materials)
    stats = {}
    for name, start, count, gate in (("first", 80000, 120, gate1), ("second", 90000, 160, gate2)):
        layouts = [signature(make_task(i), materials) for i in range(start, start+count)]
        stats[name] = dict(total=count, unique=len(set(layouts)), in_training=sum(k in seen for k in layouts),
                           in_training_or_gate=sum(k in seen | gate for k in layouts))
    return stats


def unseen(count):
    excluded = set()
    for start, n in ((1000, 400), (20000, 300), (30000, 600), (50000, 120),
                     (80000, 120), (90000, 160)):
        excluded.update(signatures(start, n))
    cases = []
    for i in range(110000, 130000):
        task = make_task(i)
        key = signature(task)
        if key not in excluded:
            cases.append((i, task))
            excluded.add(key)
            if len(cases) == count:
                return cases
    raise ValueError(f"Only found {len(cases)} distinct eligible layouts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = unseen(48)
    with args.output.open("x", encoding="utf8") as out:
        print(json.dumps(dict(layout=audit(False), with_grips=audit(True))), file=out, flush=True)
        for seed in (42, 43, 44):
            model, skills, threshold = load_policy(args.root/"learned_planning"/f"policy.{seed}.pt")
            dynamics = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            runner = PolicyRunner(model, skills, dynamics, threshold)
            for i, task in cases:
                result = run_case(runner, task, seed*100000+i, True)
                print(json.dumps(dict(seed=seed, index=i, results=result)), file=out, flush=True)
            print(seed, flush=True)


if __name__ == "__main__":
    main()
