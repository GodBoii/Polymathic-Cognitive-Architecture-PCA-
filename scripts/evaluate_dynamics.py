"""Frozen tests for learned transitions, uncertain outcomes, planning and observer memory."""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.learned_dynamics import OPS, event_tensor, load_dynamics, resolve_rooms
from scripts.transition_data import collect, room_of, simulate


def trajectories(model, data):
    parents, hidden, actions, truth, labels = data
    state, flags = parents[:, 0], hidden[:, 0]
    history = []
    metrics = {}
    for step, event in enumerate(actions.unbind(1), 1):
        state, flags = model.step(state, flags, event)
        exact = ((state == truth[:, step-1]) & (flags == labels[:, step-1])).all(-1)
        history.append(exact)
        if step in (1, 8, 32, 64):
            metrics[str(step)] = dict(exact=int(exact.sum()),
                                      rooms=float((resolve_rooms(state) == resolve_rooms(truth[:, step-1])).float().mean()))
    flat = [v.flatten(0, 1) for v in data]
    pred, visibility = model.step(*flat[:3])
    unchanged = ((flat[0] == flat[3]) & (flat[1] == flat[4])).all(-1)
    correct = ((pred == flat[3]) & (visibility == flat[4])).all(-1)
    return dict(episodes=len(state), entities=state.size(1), horizons=metrics,
                full_trajectory=int(torch.stack(history).all(0).sum()),
                transitions=len(pred), exact_next=int(correct.sum()), copy_next=int(unchanged.sum()),
                changed_correct=int((correct & ~unchanged).sum()),
                by_action={op: [int(correct[flat[2][:, 0] == i].sum()), int((flat[2][:, 0] == i).sum())]
                           for i, op in enumerate(OPS)})


def viewpoints(model, count=512):
    # Agents see different subsets of one actual history. No event arguments
    # are passed to an observer who missed a move.
    rng = random.Random(501)
    worlds, actions, answers, probes = [], [], [], []
    size = 10
    for _ in range(count):
        obj, box, actor = rng.sample(range(size), 3)
        a, b, c, d = rng.sample(range(size, size+4), 4)
        initial = [size+4]*size
        initial[obj], initial[box] = box, a
        moves = [event_tensor("move", actor, box, target) for target in (b, c, d)]
        unseen = event_tensor("unobserved", size+4, size+4, size+4)
        for mask, answer in [(7, d), (1, b), (2, c), (0, a)]:
            worlds.append(initial)
            actions.append([moves[j] if mask & (1 << j) else unseen for j in range(3)])
            answers.append(answer)
            probes.append(obj)
    p = torch.tensor(worlds)
    final, _ = model.rollout(p, torch.zeros_like(p).bool(), torch.tensor(actions))
    actual = resolve_rooms(final)[torch.arange(len(p)), probes].view(count, 4)
    expected = torch.tensor(answers).view(count, 4)
    return dict(worlds=count, all_views_exact=int((actual == expected).all(1).sum()),
                correct=int((actual == expected).sum()),
                report_reality_correct=int((expected == expected[:, :1]).sum()))


def delivery(rng, size, depth):
    order = rng.sample(range(size), size)
    actor, item = order[:2]
    containers = order[2:6]
    outer = rng.choice(containers)
    home, goal, other, spare = rng.sample(range(size, size+4), 4)
    state = [home]*size
    path = [item, *order[6:6+depth-1], outer]
    for child, parent in zip(path, path[1:]):
        state[child] = parent
    # Exactly one reliable plan, one risky shortcut and three wrong containers.
    plans = []
    for obj, risk in [(c, False) for c in containers] + [(outer, True)]:
        plans.append([event_tensor("pick", actor, obj, size+4, risk),
                      event_tensor("walk", actor, size+4, goal)])
    rng.shuffle(plans)
    return state, plans, item, goal


def planning(model, depth, count=512):
    rng = random.Random(6000+depth)
    size = 20
    cases = [delivery(rng, size, depth) for _ in range(count)]
    state = torch.tensor([case[0] for case in cases]).repeat_interleave(5, dim=0)
    actions = torch.tensor([case[1] for case in cases]).flatten(0, 1)
    query, goal = [torch.tensor([c[k] for c in cases]).repeat_interleave(5) for k in (2, 3)]
    flags = torch.zeros_like(state).bool()
    rows = torch.arange(len(state))
    forecast = model.forecast(state, flags, actions, query, 0)[rows, goal-size].view(count, 5)
    modal = model.forecast(state, flags, actions, query)[rows, goal-size].view(count, 5)
    immediate = model.forecast(state, flags, actions[:, :1], query)[rows, goal-size].view(count, 5)
    # Ground truth from independent simulator, including the failed pickup branch.
    reward = []
    for initial, plans, item, target in cases:
        for plan in plans:
            utility = 0.
            for success, prob in [(True, .7), (False, .3)]:
                p, h = initial, [False]*size
                for action in plan:
                    p, h = simulate(p, h, action, success)
                utility += prob * (room_of(p, item) == target)
            reward.append(utility)
    expected = torch.tensor(reward).view(count, 5)
    assert torch.allclose(expected.sum(1), torch.full((count,), 1.7))
    risky = forecast[expected == .7]
    outcomes = torch.tensor([rng.random() < .7 for _ in risky]).float()
    result = dict(cases=count, containment=depth, true_risk_success=.7,
                  observed=float(outcomes.mean()), predicted=float(risky.mean()),
                  brier=float(((risky-outcomes)**2).mean()),
                  always_success_brier=float(((1-outcomes)**2).mean()))
    for name, scores in [("one_step", immediate), ("modal", modal), ("branching", forecast)]:
        selected = expected[torch.arange(count), scores.argmax(1)]
        result[name] = dict(reliable=int((selected == 1).sum()), risky=int((selected == .7).sum()),
                            expected_success=float(selected.mean()))
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("train/runs/dynamics"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = collect(30001, 256, 64, 20)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            path = args.models/f"model.{seed}.pt"
            model = load_dynamics(path)
            row = dict(training=torch.load(path, weights_only=True)["config"],
                       deterministic=trajectories(model, data), views=viewpoints(model),
                       planning=[planning(model, depth) for depth in (1, 5, 12)])
            print(json.dumps(row), file=out, flush=True)
            print(seed, row["deterministic"]["full_trajectory"], row["views"], row["planning"][-1])


if __name__ == "__main__":
    main()
