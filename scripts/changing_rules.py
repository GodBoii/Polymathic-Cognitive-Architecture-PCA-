"""Paired prequential evaluation of changing delivery rules on a single CPU thread."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.hierarchical_planner import Experience
from model_core.rule_memory import RuleMemory
from model_core.self_practice import ProgressModel, Replay, attempt
from scripts.delivery_world import DeliveryWorld, DOORS, reliability
from scripts.planning_dataset import make_task

SCHEDULES = {
    "stable": ("normal",)*5,
    "joint": ("normal", "reversed", "normal", "reversed", "normal"),
    "reverse": ("reversed", "normal", "reversed", "normal", "reversed"),
    "partial": ("normal", "grips_only", "reversed", "doors_only", "normal"),
    "uneven": ("reversed", "grips_only", "normal", "reversed", "normal", "grips_only", "reversed"),
}
LENGTHS = {name: (24,)*5 for name in SCHEDULES}
LENGTHS["uneven"] = (17, 9, 29, 12, 21, 8, 24)
MODES = ("reset", "pooled", "decay", "contexts", "online", "informed")
PROBES = ("grip/cloth", "grip/metal") + tuple(f"door/{a}-{b}/loaded" for a, b in DOORS)


class Informed:
    def __init__(self, regime):
        self.regime = regime

    def rate(self, key):
        return reliability(key, self.regime)

    def observe(self, key, worked):
        pass


def challenge(index):
    task = make_task(500000+index)
    if index % 2:
        return task
    # Force a real choice of handles for nested cargo, with fewer spare turns.
    rng = random.Random(600000+index)
    by_name = dict(zip(("entity3", "entity4"), rng.sample(["cloth", "metal"], 2)))
    grips = tuple(by_name.get(n, rng.choice(("cloth", "metal"))) for n in task.names)
    return replace(task, grips=grips, budget=12)


def run_stream(data, seed, schedule, mode):
    torch.manual_seed(seed)
    model = ProgressModel()
    model.load_state_dict(data["state"])
    if mode == "online":
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
        replay = Replay(256, seed)
    memory = RuleMemory() if mode in ("contexts", "online") else Experience()
    rows = []
    for phase, regime in enumerate(SCHEDULES[schedule]):
        for _ in range(LENGTHS[schedule][phase]):
            index = len(rows) + (120 if schedule == "uneven" else 0)
            task = challenge(index)
            if mode == "reset":
                memory = Experience()
            elif mode == "decay":
                memory.discount(.85)
            elif mode == "informed":
                memory = Informed(regime)
            rates = [round(memory.rate(key), 6) for key in PROBES]
            world = DeliveryWorld(task, seed*1000000+index, regime)
            success, records, trace = attempt(task, world, data["skills"], model, memory=memory)
            rows.append([int(success), len(trace), *rates])
            if isinstance(memory, RuleMemory):
                memory.finish_mission()
            if mode == "online":
                replay.update(model, optimizer, records, steps=2)
    return dict(seed=seed, schedule=schedule, mode=mode, trials=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs/self_practice"))
    parser.add_argument("--output", type=Path, default=Path("train/runs/changing_rules.jsonl"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            data = torch.load(args.root/f"replay.{seed}.pt", map_location="cpu", weights_only=True)
            for schedule in SCHEDULES:
                totals = {}
                for mode in MODES:
                    result = run_stream(data, seed, schedule, mode)
                    totals[mode] = sum(row[0] for row in result["trials"])
                    print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
                print(seed, schedule, totals, flush=True)


if __name__ == "__main__":
    main()
