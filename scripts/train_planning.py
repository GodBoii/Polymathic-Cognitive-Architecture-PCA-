"""Imitate subgoals, predict observed returns and estimate the benefit of extra rollouts."""
import argparse
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.hierarchical_planner import Experience, context_key, satisfied
from model_core.planning_policy import PlanningPolicy, mine_skills, proposals
from scripts.delivery_world import DeliveryWorld
from scripts.planning_dataset import demonstration, make_task


def rate_memory(rng):
    # Sparse prior observations, generated independently from evaluation episodes.
    memory = Experience()
    for material, chance in (("plain", .9), ("metal", .35), ("cloth", .96)):
        for _ in range(rng.randint(0, 12)):
            memory.observe("grip/"+material, rng.random() < chance)
    return memory


def collect_examples(seed, tasks, demos, skills):
    rng = random.Random(seed)
    examples, outcomes = [], []
    for i, (task, demo) in enumerate(zip(tasks, demos)):
        if not demo:
            continue
        for rep in range(4):
            memory = rate_memory(rng)
            world = DeliveryWorld(task, seed*100000+i*4+rep, "certain" if not rep else "normal")
            state = task.initial
            left = task.budget if rep == 0 else rng.randint(8, task.budget)
            records = []
            for segment in demo:
                cargo = segment[-1].arg
                dest = next(a.arg for a in reversed(segment) if a.verb == "walk")
                for action in segment:
                    while left > 0:
                        choices, x = proposals(task, state, left, skills, memory)
                        label = next((j for j, (obj, room, _) in enumerate(choices)
                                      if (obj, room) == (cargo, dest)), None)
                        if label is not None:
                            records.append((x, label))
                        key = context_key(task, state, action)
                        state, worked = world(state, action)
                        memory.observe(key, worked)
                        left -= 1
                        if worked:
                            break
                if left <= 0:
                    break
            success = float(len(satisfied(task, state)) == len(task.goals))
            outcomes.append(success)
            examples.extend((features, label, success) for features, label in records)
    return examples, dict(trajectories=len(outcomes), successes=int(sum(outcomes)),
                          failures=int(len(outcomes)-sum(outcomes)), decisions=len(examples))


def fit(seed, examples):
    torch.manual_seed(seed)
    model = PlanningPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006)
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(r[0], dtype=torch.float32) for r in examples],
                                         batch_first=True)
    mask = torch.arange(x.size(1))[None, :] >= torch.tensor([len(r[0]) for r in examples])[:, None]
    labels = torch.tensor([r[1] for r in examples])
    returns = torch.tensor([r[2] for r in examples])
    for _ in range(600):
        idx = torch.randint(len(x), (96,))
        logits, values = model(x[idx])
        policy_loss = F.cross_entropy(logits.masked_fill(mask[idx], -1e6), labels[idx])
        predicted = values.gather(1, labels[idx, None]).flatten()
        loss = policy_loss + F.binary_cross_entropy_with_logits(predicted, returns[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("train/runs/learned_planning"))
    parser.add_argument("--tasks", type=int, default=400)
    args = parser.parse_args()
    if not 64 <= args.tasks <= 19000:
        parser.error("Use 64 to 19000 demonstrations to keep the gate split disjoint")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [make_task(1000+i) for i in range(args.tasks)]
    demos = [demonstration(task) for task in tasks]
    skills = mine_skills(demos)
    for seed in (42, 43, 44):
        examples, stats = collect_examples(seed, tasks, demos, skills)
        model = fit(seed, examples)
        stats.update(seed=seed, tasks=len(tasks), solved=sum(bool(d) for d in demos),
                     skills={" ".join(k): v for k,v in skills.items()},
                     params=sum(p.numel() for p in model.parameters()))
        torch.save(dict(state=model.state_dict(), skills=skills, stats=stats, threshold=0.),
                   args.output/f"base.{seed}.pt")
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
