"""Test saved strategy reuse and response to an unannounced blocked door."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time

from benchmark_hierarchy import check, DeliveryWorld, Experience, Search, execute, load_dynamics, mission, torch


def run(model, seed, count, path):
    memory = Experience()
    for i in range(count):
        task = mission(81000+i, "mixed", 12)
        memory.discount(.85)
        memory.save(path)
        # Compare identical starting experiences. Only the search shortcut differs.
        for mode in ("search", "reuse"):
            snapshot = Experience.load(path)
            started = time.perf_counter()
            report = execute(Search(task, model, snapshot), DeliveryWorld(task, 1700*seed+i),
                             reuse=mode == "reuse")
            elapsed = time.perf_counter()-started
            check(task, report)
            yield summary(seed, i, mode, report, elapsed)
            if mode == "search":
                memory = snapshot
    # Freeze memory and block the first loaded crossing of a previously feasible plan.
    for i in range(12):
        task = mission(90000+i, "mixed", 12)
        nominal = execute(Search(task, model, deepcopy(memory)), DeliveryWorld(task, i, "certain"), reuse=True)
        assert nominal["success"]
        block = next(s["context"] for s in nominal["trace"] if s["context"].endswith("/loaded"))
        for mode in ("jam_stop", "jam_repair"):
            started = time.perf_counter()
            report = execute(Search(task, model, deepcopy(memory)),
                             DeliveryWorld(task, i, "certain", jam=block),
                             repair=mode == "jam_repair", reuse=True)
            elapsed = time.perf_counter()-started
            check(task, report)
            assert report["failures"]
            yield dict(**summary(seed, i, mode, report, elapsed), jam=block)


def summary(seed, i, mode, report, elapsed):
    return dict(seed=seed, episode=i, mode=mode, seconds=round(elapsed, 6),
                **{key: report[key] for key in ("success", "steps", "expanded", "reused",
                                                "network_calls", "repairs", "switched", "failures")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("train/runs/averaged"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            model = load_dynamics(args.models/f"model.{seed}.pt")
            for row in run(model, seed, 48, Path(tmp)/"memory.json"):
                print(json.dumps(row), file=out, flush=True)
            print("Completed", seed, flush=True)


if __name__ == "__main__":
    main()
