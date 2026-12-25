"""Plan, execute in simulation, and retain experience for future missions."""
import argparse
import json
from pathlib import Path

import torch

from plan_world import bind, load_dynamics, load_reader, ROOMS
from model_core.hierarchical_planner import Experience, Search, Task, execute, location, satisfied
from scripts.delivery_world import DeliveryWorld, DOORS


STORY = ("Sam enters the kitchen. Coin is in pouch. Key is in pouch. Pouch is in case. "
         "Case is in kitchen. Book is in crate. Crate is in garden.")
GOALS = {"coin": "garden", "key": "garden", "book": "office"}


def parse_task(reader, model, story, actor, goals, grips, budget):
    events = reader.read(story)
    index, actions = bind(events)
    size = len(index)-5
    names = tuple(list(index)[:size])
    if actor not in names or any(i not in names or dest not in ROOMS for i, dest in goals.items()):
        raise ValueError("Use named objects, a named courier and supported rooms")
    if any(i not in names or v not in ("plain", "cloth", "metal") for i, v in grips.items()):
        raise ValueError("Use plain, cloth or metal grips on known objects")
    for e in events:
        if e.action not in ("place", "walk") or (e.agent and e.agent != actor):
            raise ValueError("Start with static facts and the courier's starting room")
        if e.item in ROOMS or e.item == actor or (e.action == "walk" and e.target not in ROOMS):
            raise ValueError("Invalid starting location")
    if len({e.item or e.agent for e in events}) != len(events):
        raise ValueError("Specify each initial location once")
    p = torch.full((1, size), size+4)
    initial, _ = model.rollout(p, torch.zeros_like(p).bool(), actions[None, :])
    return Task(names, index[actor], tuple(initial[0].tolist()),
                tuple((index[item], ROOMS.index(room)) for item, room in goals.items()),
                DOORS, tuple(grips.get(name, "plain") for name in names), budget)


def describe(task, result):
    trace = []
    for step in result["trace"]:
        verb, arg = step["action"], step["arg"]
        target = ROOMS[arg] if verb == "walk" else task.names[arg]
        trace.append(dict(step=step["step"], goal=task.names[step["goal"]],
                          cargo=task.names[step["cargo"]], action=f"{verb} {target}",
                          predicted_success=step["estimated_success"], worked=step["worked"]))
    final = result["final"]
    done = satisfied(task, final)
    return dict(complete=result["success"], reason=result["reason"], steps=result["steps"], repairs=result["repairs"],
                switches=result["switched"], reused=result["reused"], recognized_options=result["recalled"],
                goals={task.names[i]: dict(target=ROOMS[dest], achieved=i in done,
                                            location=(*ROOMS, "unknown")[location(final, i)])
                       for i, dest in task.goals}, trace=trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--story", default=STORY)
    parser.add_argument("--actor", default="sam")
    parser.add_argument("--goals", type=json.loads)
    parser.add_argument("--grips", type=json.loads)
    parser.add_argument("--budget", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    parser.add_argument("--draw", type=int, default=7)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--reuse", action="store_true", help="Try verified successful subplans before searching")
    parser.add_argument("--regime", choices=("normal", "reversed", "certain"), default="normal")
    parser.add_argument("--jam", help="Always fail one context, e.g. door/0-1/loaded")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.goals is None:
        if args.story != STORY:
            parser.error("Specify --goals with a custom story")
        args.goals = GOALS
    if args.grips is None:
        args.grips = {"pouch": "cloth", "case": "metal", "crate": "metal"} if args.story == STORY else {}
    if not all(isinstance(d, dict) for d in (args.grips, args.goals)):
        parser.error("Use JSON objects for goals and grips")
    if args.jam:
        valid = {f"door/{min(a,b)}-{max(a,b)}/{load}" for a,b in DOORS for load in ("loaded", "empty")}
        valid.update({"grip/plain", "grip/metal", "grip/cloth"})
        if args.jam not in valid:
            parser.error("Unknown jam context")
    model = load_dynamics(args.root/"averaged"/f"model.{args.seed}.pt")
    reader = load_reader(args.root/"dynamic"/f"event.{args.seed}.pt")
    try:
        task = parse_task(reader, model, args.story, args.actor.lower(), args.goals, args.grips, args.budget)
        memory = Experience.load(args.memory) if args.memory and args.memory.exists() else Experience()
        memory.discount(.85)
        result = execute(Search(task, model, memory), DeliveryWorld(task, args.draw, args.regime, args.jam), reuse=args.reuse)
    except ValueError as error:
        parser.error(str(error))
    if args.memory:
        memory.save(args.memory)
    print(json.dumps(dict(episode=memory.episodes, **describe(task, result)), indent=2))


if __name__ == "__main__":
    main()
