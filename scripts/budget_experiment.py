"""Train a second routing model and compare against within-domain randomized allocation."""
import argparse
import json
from pathlib import Path

from fit_imagination_gate import (DeliveryWorld, PolicyRunner, load_dynamics, load_policy, make_task, torch)
from model_core.hierarchical_planner import Experience
from model_core.planning_policy import proposals
from torch import nn


def inputs(task, runner):
    _, x = proposals(task, task.initial, task.budget, runner.skills, Experience())
    if not x:
        raise ValueError("No candidate subgoal within the current action budget")
    features = torch.tensor(x, dtype=torch.float32)
    logits, raw_values = runner.model(features)
    values = raw_values.sigmoid()
    top = logits.topk(min(4, len(logits))).indices
    if len(top) < 4:
        top = torch.cat((top, top[-1:].expand(4-len(top))))
    best = top[0]
    return torch.cat((values[top], logits.softmax(0)[top],
                      features[best, [0, 1, 4, 7, 8, 9, 10, 12, 14]],
                      features[top, 1], features[top, 8])).detach()


@torch.no_grad()
def paired_cases(runner, seed, offset, domain, count):
    samples = []
    for i in range(count):
        task = make_task(offset+i, domain)
        draw = seed*100000 + offset+i
        simple, extra = [runner.execute(task, DeliveryWorld(task, draw), mode)
                         for mode in ("value", "lookahead")]
        samples.append((inputs(task, runner), simple["success"], extra["success"], extra["explored"]))
    x, base, extra, cost = zip(*samples)
    return torch.stack(x), torch.tensor(base).float(), torch.tensor(extra).float(), torch.tensor(cost)


def fit(seed, data):
    torch.manual_seed(seed)
    x, basic, extra, _ = data
    mu, sd = x.mean(0), x.std(0).clamp_min(.1)
    model = nn.Sequential(nn.Linear(x.size(1), 12), nn.Tanh(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.05)
    for _ in range(100):
        prediction = model((x-mu)/sd).flatten()
        loss = (prediction-(extra-basic)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    cutoff = float(model((x-mu)/sd).detach().quantile(2/3))
    return model.eval(), mu, sd, cutoff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            root = args.root/"learned_planning"
            model, skills, cutoff = load_policy(root/f"policy.{seed}.pt")
            dynamics = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            runner = PolicyRunner(model, skills, dynamics, cutoff)
            train = paired_cases(runner, seed, 30000, "ring", 600)
            gate, mu, sd, threshold = fit(seed, train)
            weights = root/f"budget.{seed}.pt"
            if weights.exists():
                raise FileExistsError(weights)
            torch.save(dict(state=gate.state_dict(), mean=mu, std=sd, threshold=threshold), weights)
            for k, domain in enumerate(("ring", "line", "star")):
                x, basic, extra, cost = paired_cases(runner, seed, 90000+1000*k, domain, 160)
                prediction = gate((x-mu)/sd).detach().flatten()
                use = prediction >= threshold
                row = dict(seed=seed, domain=domain, n=len(x), value=int(basic.sum()), full=int(extra.sum()),
                           chosen=int(use.sum()), adaptive=int(torch.where(use, extra, basic).sum()),
                           random_expectation=float(basic.sum()+use.float().mean()*(extra-basic).sum()),
                           simulations=int(cost[use].sum()), full_simulations=int(cost.sum()),
                           gain_wins=int((use & (extra>basic)).sum()), gain_losses=int((use & (extra<basic)).sum()))
                print(json.dumps(row), file=out, flush=True)
                print(row, flush=True)


if __name__ == "__main__":
    main()
