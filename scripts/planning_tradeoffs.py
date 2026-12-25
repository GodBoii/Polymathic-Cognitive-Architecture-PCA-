"""Held-out expected-utility test. Each candidate targets a distinct container."""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.learned_dynamics import event_tensor, load_dynamics
from scripts.transition_data import room_of, simulate


def tasks(count, seed=93041):
    rng = random.Random(seed)
    size = 20
    for i in range(count):
        order = rng.sample(range(size), size)
        actor, query, *boxes = order
        home, goal, other, _ = rng.sample(range(size, size+4), 4)
        parents = [home]*size
        depth = rng.randint(2, 15)
        links = [query] + boxes[:depth]
        for child, parent in zip(links, links[1:]):
            parents[child] = parent
        safe, risky = rng.sample(boxes[:depth], 2)
        alternatives = [safe, risky, boxes[-1], boxes[-2]]
        rng.shuffle(alternatives)
        # Pay a fixed handling cost regardless of success. Both distractors
        # share prices and risk labels with the two useful actions.
        cost = (.15, .25, .35, .45)[i % 4]
        plans, prices, rewards = [], [], []
        for obj in alternatives:
            fragile = obj in (risky, boxes[-2])
            plan = [event_tensor("pick", actor, obj, size+4, fragile),
                    event_tensor("walk", actor, size+4, other),
                    event_tensor("walk", actor, size+4, goal)]
            plans.append(plan)
            prices.append(0 if fragile else cost)
            success = 0.
            for worked, probability in [(True, .7), (False, .3)]:
                p, flags = parents, [False]*size
                for action in plan:
                    p, flags = simulate(p, flags, action, worked)
                success += probability * (room_of(p, query) == goal)
            rewards.append(success)
        assert sorted(rewards) == [0., 0., .7, 1.]
        yield parents, plans, query, goal, prices, rewards


@torch.no_grad()
def evaluate(model, cases):
    p, actions, query, goal, cost, reward = [torch.tensor(x) for x in zip(*cases)]
    batch, size = p.shape
    p = p.repeat_interleave(4, 0)
    hidden = torch.zeros_like(p, dtype=torch.bool)
    actions = actions.flatten(0, 1)
    scores = {}
    for name, steps, branch in [("myopic", 1, None), ("modal", 3, None), ("branch", 3, 0)]:
        probs = model.forecast(p, hidden, actions[:, :steps], query.repeat_interleave(4), branch)
        scores[name] = probs.gather(1, (goal-size).repeat_interleave(4)[:, None]).reshape(batch, 4)
    # Strong baseline with perfect object-path knowledge but an unconditional safe preference.
    scores["safe_first"] = (reward == 1).float()
    utility = reward-cost
    result = dict(cases=batch, oracle=float(utility.max(1).values.mean()),
                  predicted_risky=float(scores["branch"][reward == .7].mean()))
    for name, estimates in scores.items():
        choice = (estimates-cost).argmax(1)
        achieved = utility.gather(1, choice[:, None]).flatten()
        correct = choice == utility.argmax(1)
        result[name] = dict(optimal=int(correct.sum()), expected_utility=float(achieved.mean()),
                            by_price={str(v): int(correct[cost.max(1).values == v].sum())
                                      for v in (.15, .25, .35, .45)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, default=Path("train/runs/dynamics"))
    parser.add_argument("--averaged", type=Path, default=Path("train/runs/averaged"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cases = list(tasks(1024))
    with args.output.open("x", encoding="utf8") as log:
        for name, folder in (("pilot", args.pilot), ("averaged", args.averaged)):
            for seed in (42, 43, 44):
                model = load_dynamics(folder/f"model.{seed}.pt")
                result = evaluate(model, cases)
                print(json.dumps(dict(training=name, seed=seed, **result)), file=log)
                print(name, seed, result["predicted_risky"], result["branch"])
