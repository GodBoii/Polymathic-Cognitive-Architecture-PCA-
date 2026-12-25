"""Learn the difference in mission outcome between imitation and extra rollouts."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.learned_dynamics import load_dynamics
from model_core.learned_planner import PolicyRunner
from model_core.planning_policy import load_policy
from scripts.delivery_world import DeliveryWorld
from scripts.planning_dataset import make_task


def gain_dataset(runner, seed, count):
    samples = []
    for i in range(count):
        task = make_task(20000+i)
        draw = seed*100000 + 20000+i
        basic, extra = [runner.execute(task, DeliveryWorld(task, draw), mode)
                        for mode in ("greedy", "lookahead")]
        if not basic["decisions"]:
            continue
        gain = int(extra["success"])-int(basic["success"])
        samples.append((basic["decisions"][0]["gate_x"], gain))
    return torch.tensor([x for x, _ in samples]), torch.tensor([r for _, r in samples]).float()


def fit(model, x, y):
    optimizer = torch.optim.AdamW(model.gate.parameters(), lr=.01)
    for _ in range(300):
        loss = (model.gate(x).flatten()-y).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    # Devote the extra budget to the highest predicted third of training cases.
    return float(model.gate(x).detach().quantile(2/3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in (42, 43, 44):
        base = args.root/"learned_planning"
        out = base/f"policy.{seed}.pt"
        if out.exists():
            raise FileExistsError(out)
        model, skills, _ = load_policy(base/f"base.{seed}.pt")
        dynamics = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
        x, y = gain_dataset(PolicyRunner(model, skills, dynamics, 0.), seed, args.count)
        cutoff = fit(model, x, y)
        stats = dict(seed=seed, examples=len(x), wins=int((y>0).sum()), losses=int((y<0).sum()), threshold=cutoff)
        torch.save(dict(state=model.state_dict(), skills=skills, threshold=cutoff, stats=stats), out)
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
