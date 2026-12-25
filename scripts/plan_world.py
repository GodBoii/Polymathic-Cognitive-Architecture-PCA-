"""Evaluate alternative delivery plans with learned transitions, without importing the simulator."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.event_reader import load_reader, PRONOUNS
from model_core.language_workspace import ROOMS
from model_core.learned_dynamics import event_tensor, load_dynamics, resolve_rooms

STORY = ("The key is in the pouch. The pouch is in the case. The case is in the hall. "
         "The bag is in the hall. Sam enters the hall. Lee moves the case to the office. "
         "Sam enters the office.")


def bind(events):
    """Bind explicit mentions in first-seen order without applying event semantics."""
    index = {}
    for event in events:
        for name in (event.agent, event.item, event.target):
            if name in PRONOUNS or name == "it" or event.source or event.empty:
                raise ValueError("Use explicit names without source or empty modifiers")
            if name and name not in ROOMS:
                index.setdefault(name, len(index))
    size = len(index)
    if not 1 <= size <= 64:
        raise ValueError("Use between one and 64 entities")
    index.update({room: size+i for i, room in enumerate(ROOMS)})
    index[""] = size+4
    actions = [event_tensor(e.action, index[e.agent], index[e.item], index[e.target]) for e in events]
    return index, torch.tensor(actions)


@torch.no_grad()
def plan(model, reader, story, actor, query, goal, options, missed, pickup_rate=None):
    events = reader.read(story)
    index, actions = bind(events)
    size = len(index)-5
    unknown = size+4
    if any(not 1 <= step <= len(events) for step in missed):
        raise ValueError("Missing-event indices start at one and must be in the story")
    if goal not in ROOMS or any(index.get(n, unknown) >= size for n in (query, actor)):
        raise ValueError("Name a known actor and object and a supported goal room")
    if not options:
        raise ValueError("Give at least one candidate")
    observed = actions.clone()
    for step in missed:
        observed[step-1] = torch.tensor(event_tensor("unobserved", unknown, unknown, unknown))
    views = torch.stack((actions, observed))
    initial = torch.full((2, size), unknown)
    state, hidden = model.rollout(initial, torch.zeros_like(initial).bool(), views)
    rooms = resolve_rooms(state)
    names = (*ROOMS, "unknown")
    report = dict(query=query, goal=goal, missed=sorted(missed), pickup_rate=pickup_rate,
                  current=names[int(rooms[0, index[query]])-size],
                  observer=names[int(rooms[1, index[query]])-size], plans=[])
    if rooms[0, index[query]] == unknown:
        return dict(report, decision=None, reason="Query location is unknown")
    if rooms[0, index[query]] == index[goal]:
        return dict(report, decision=None, reason="Already at goal")
    for name, risky, price in options:
        if name == actor or index.get(name, unknown) >= size or not 0 <= price <= 1:
            raise ValueError("Invalid pickup candidate or cost")
        if rooms[0, index[name]] != rooms[0, index[actor]] or rooms[0, index[actor]] == unknown:
            report["plans"].append(dict(item=name, available=False))
            continue
        sequence = torch.tensor([[event_tensor("pick", index[actor], index[name], unknown, risky),
                                  event_tensor("walk", index[actor], unknown, index[goal])]])
        mass = model.forecast(state[:1], hidden[:1], sequence, torch.tensor([index[query]]), 0, pickup_rate=pickup_rate)[0]
        score = float(mass[ROOMS.index(goal)])
        report["plans"].append(dict(item=name, available=True, risky=risky, cost=price,
                                    success=round(score, 6), utility=round(score-price, 6),
                                    outcomes={room: round(p, 6) for room, p in zip(names, mass.tolist())}))
    valid = [p for p in report["plans"] if p["available"]]
    best = max(valid, key=lambda p: p["utility"], default=None)
    if not best or best["utility"] <= 0:
        return dict(report, decision=None, reason="No available plan with positive expected utility")
    return dict(report, decision=f"{actor} picks up {best['item']} and goes to the {goal}.")


def option(text):
    try:
        obj, mode, price = text.lower().split(",")
        if mode not in {"safe", "risky"}:
            raise ValueError
        return obj, mode == "risky", float(price)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected object,safe|risky,cost") from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    parser.add_argument("--story", default=STORY)
    parser.add_argument("--actor", default="sam")
    parser.add_argument("--query", default="key")
    parser.add_argument("--goal", default="garden")
    parser.add_argument("--option", action="append", type=option)
    parser.add_argument("--miss", type=int, action="append", help="Event missed by a second observer")
    parser.add_argument("--counted", action="store_true", help="Use the calibration audit pickup rate")
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = load_dynamics(args.root/"averaged"/f"model.{args.seed}.pt")
    reader = load_reader(args.root/"dynamic"/f"event.{args.seed}.pt")
    options = args.option or [("case", False, .15), ("pouch", True, 0.), ("bag", False, 0.)]
    missed = args.miss or ([6] if args.story == STORY else [])
    rate = None
    if args.counted:
        path = args.root/"averaged"/f"pickup.{args.seed}.json"
        if not path.exists():
            parser.error("Run calibration_audit.py with an output in the averaged directory first")
        rate = json.loads(path.read_text(encoding="utf8"))["rate"]
    try:
        result = plan(model, reader, args.story, args.actor.lower(), args.query.lower(),
                      args.goal.lower(), options, missed, rate)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
