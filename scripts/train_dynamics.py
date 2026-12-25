"""Fit shared transitions solely from before/action/after observations."""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.learned_dynamics import LearnedDynamics, OPS
from scripts.transition_data import collect


def train(seed, steps, device, averaging=True):
    torch.manual_seed(seed)
    model = LearnedDynamics().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.005)
    dataset = [t.flatten(0, 1).to(device) for t in collect(seed, 2048, 8, 6, stochastic=True)]
    parents, hidden, actions, actual, flags = dataset
    average = copy.deepcopy(model).requires_grad_(False)
    for step in range(steps):
        idx = torch.randint(len(parents), (128,), device=device)
        mass, logits = model(parents[idx], hidden[idx], actions[idx])
        likelihood = mass.gather(2, actual[idx, :, None]).squeeze(-1)
        if not (likelihood > 0).all():
            raise ValueError("Observation outside transition support")
        loss = -likelihood.log().mean() + F.binary_cross_entropy_with_logits(logits, flags[idx].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if averaging and step >= steps // 2:
            for avg, current in zip(average.parameters(), model.parameters()):
                avg.lerp_(current.detach(), 1/(step-steps//2+1))
    if averaging:
        model = average
    return model.cpu().eval(), dict(seed=seed, steps=steps, averaging=averaging, observations=len(parents),
                                    risky=int(actions[:, 4].sum()), parameters=sum(p.numel() for p in model.parameters()),
                                    device=device, torch=str(torch.__version__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("train/runs/dynamics"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--last-iterate", action="store_true", help="Reproduce the pilot without weight averaging")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    for seed in (42, 43, 44):
        model, config = train(seed, args.steps, args.device, not args.last_iterate)
        torch.save(dict(state=model.state_dict(), ops=OPS, config=config), args.output/f"model.{seed}.pt")
        print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
