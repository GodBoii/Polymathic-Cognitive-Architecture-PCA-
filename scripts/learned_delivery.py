"""Run a trained policy on controlled-English facts, with optional room inspections."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from autonomous_delivery import (DeliveryWorld, GOALS, ROOMS, STORY, load_dynamics, load_reader,
                                 parse_task)
from model_core.hierarchical_planner import Experience, location, satisfied
from model_core.learned_planner import PolicyRunner, inspect_source
from model_core.planning_policy import load_policy
from model_core.self_practice import ProgressModel, attempt
from model_core.rule_memory import RuleMemory


def run(args):
    path = args.rule_memory
    if path is None:
        return deliver(args, Experience())
    if args.mode not in ("recent", "replay", "novelty"):
        raise ValueError("Use --rule-memory with recent, replay or novelty")
    memory = RuleMemory.load(path) if path.exists() else RuleMemory()
    result = deliver(args, memory)
    memory.finish_mission()
    memory.save(path)
    result["rule_memory"] = dict(episodes=memory.episodes, next_rates={
        k: round(memory.rate(k), 4) for k in ("grip/cloth", "grip/metal",
                                              "door/0-1/loaded", "door/0-3/loaded")})
    return result


def deliver(args, memory):
    root = args.root
    dynamics = load_dynamics(root/"averaged"/f"model.{args.seed}.pt")
    reader = load_reader(root/"dynamic"/f"event.{args.seed}.pt")
    task = parse_task(reader, dynamics, args.story, args.actor, args.goals, args.grips, args.budget)
    if args.map == "line":
        task = replace(task, doors=((0, 1), (1, 2), (2, 3)))
    if args.map == "star":
        task = replace(task, doors=((0, 1), (0, 2), (0, 3)))
    inspections = []
    state, left = task.initial, task.budget
    if args.hide:
        if args.hide not in task.names or args.hide == args.actor:
            raise ValueError("Choose a known outer container")
        index = task.names.index(args.hide)
        if state[index] < len(state) or location(state, index) == 4:
            raise ValueError("Only directly located objects can be hidden")
        actual = location(state, index)
        masked = list(state)
        masked[index] = len(state)+4
        task = replace(task, initial=tuple(masked))
        prior = {ROOMS.index(k): float(v) for k,v in args.prior.items()}
        if abs(sum(prior.values())-1.) > 1e-6:
            raise ValueError("Room probabilities must sum to one")

        def sensor(room):
            inspections.append(dict(room=ROOMS[room], found=room == actual))
            return room == actual

        env = DeliveryWorld(task, args.draw, args.regime)
        state, left, memory = inspect_source(task, env, prior, sensor, args.inspection, memory)
        if state is None:
            return dict(complete=False, reason="source not found", observations=inspections,
                        actions=task.budget-left)
    else:
        env = DeliveryWorld(task, args.draw, args.regime)
    if len(state)+4 in state:
        raise ValueError("Supply a known room for every object")
    if len(satisfied(task, state)) == len(task.goals):
        return dict(complete=True, actions=task.budget-left, observations=inspections,
                    reason="Goals already satisfied", total_simulations=0)
    if args.mode in ("recent", "replay", "novelty"):
        if not left:
            return dict(complete=False, actions=task.budget, observations=inspections,
                        reason="No turns left after inspection")
        data = torch.load(root/"self_practice"/f"{args.mode}.{args.seed}.pt",
                          map_location="cpu", weights_only=True)
        model = ProgressModel()
        model.load_state_dict(data["state"])
        current = replace(task, initial=state, budget=left)
        success, records, trace = attempt(current, env, data["skills"], model, memory=memory)
        return dict(complete=success, mode=args.mode, observations=inspections,
                    actions=task.budget-left+len(trace), total_simulations=0,
                    realized_progress=[round(reward, 4) for _, reward in records],
                    execution=[dict(action=v, target=ROOMS[i] if v == "walk" else task.names[i],
                                    success=ok) for v, i, ok in trace])
    model, skills, cutoff = load_policy(root/"learned_planning"/f"policy.{args.seed}.pt")
    policy = PolicyRunner(model, skills, dynamics, cutoff)
    selected = args.mode
    routing = None
    if args.mode == "budget":
        if args.hide:
            raise ValueError("Use adaptive mode for hidden worlds")
        from budget_experiment import inputs
        data = torch.load(root/"learned_planning"/f"budget.{args.seed}.pt", map_location="cpu", weights_only=True)
        x = inputs(task, policy)
        gate = torch.nn.Sequential(torch.nn.Linear(x.numel(), 12), torch.nn.Tanh(), torch.nn.Linear(12, 1))
        gate.load_state_dict(data["state"])
        estimated = float(gate((x-data["mean"])/data["std"]).detach())
        selected = "lookahead" if estimated >= data["threshold"] else "value"
        routing = dict(estimated_gain=estimated, threshold=data["threshold"], selected=selected)
    result = policy.execute(task, env, selected, state, left, memory)
    plans = []
    for d in result["decisions"]:
        plans.append(dict(cargo=task.names[d["cargo"]], destination=ROOMS[d["destination"]],
                          predicted_return=round(d["value"], 4), simulated_options=d["explored"],
                          proposed_skill=[a.verb for a in d["steps"]]))
    trace = [dict(action=a.verb, target=ROOMS[a.arg] if a.verb == "walk" else task.names[a.arg],
                  success=worked) for a, worked in result["trace"]]
    done = satisfied(task, result["final"])
    return dict(complete=result["success"], goals_met=[task.names[i] for i in sorted(done)],
                actions=task.budget-result["remaining"], observations=inspections,
                mode=args.mode, budget_routing=routing, simulation_threshold=round(cutoff, 4) if args.mode=="adaptive" else None,
                initial_gain_estimate=round(result["decisions"][0]["gate_score"], 4) if plans and args.mode=="adaptive" else None,
                total_simulations=result["explored"], subgoals=plans, execution=trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--story", default=STORY)
    parser.add_argument("--actor", default="sam")
    parser.add_argument("--goals", type=json.loads)
    parser.add_argument("--grips", type=json.loads)
    parser.add_argument("--budget", type=int, default=14)
    parser.add_argument("--draw", type=int, default=7)
    parser.add_argument("--regime", choices=("normal", "reversed", "certain", "grips_only",
                                            "doors_only"), default="normal")
    parser.add_argument("--rule-memory", type=Path, help="Persist practice-mode rule estimates across missions")
    parser.add_argument("--map", choices=("ring", "line", "star"), default="ring")
    parser.add_argument("--mode", choices=("greedy", "budget", "value", "lookahead", "adaptive",
                                          "primitive", "no_value", "recent", "replay", "novelty"),
                        default="lookahead")
    parser.add_argument("--hide", help="Withhold an outer object's starting room from the planner")
    parser.add_argument("--inspection", choices=("belief", "nearest", "ratio"), default="belief")
    parser.add_argument("--prior", type=json.loads, default={r:.25 for r in ROOMS})
    args = parser.parse_args()
    if args.goals is None:
        if args.story != STORY:
            parser.error("Use --goals with a custom story")
        args.goals = GOALS
    if args.grips is None:
        args.grips = {"case": "metal", "pouch": "cloth", "crate": "metal"} if args.story == STORY else {}
    if not all(isinstance(v, dict) for v in (args.goals, args.grips, args.prior)):
        parser.error("Goals, grips and prior must be JSON objects")
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(args), indent=2))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
