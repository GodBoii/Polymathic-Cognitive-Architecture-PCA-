"""End-to-end execution from shuffled controlled English with no hand-supplied plan."""
import argparse
import json
from pathlib import Path
import random

from autonomous_delivery import (DeliveryWorld, Experience, ROOMS, Search, execute, load_dynamics,
                                 load_reader, parse_task, torch)
from scripts.transition_data import room_of


def stories():
    for i in range(24):
        rng = random.Random(42400 + i)
        actor, x, y, bag, box = rng.sample([f"name{k}" for k in range(30)], 5)
        start = i % 4
        dest = (start+2) % 4
        facts = [f"{actor} enters {ROOMS[start]}", f"{x} is in {bag}", f"{bag} holds {y}",
                 f"{box} contains {bag}", f"{box} is in {ROOMS[start]}"]
        rng.shuffle(facts)
        yield ". ".join(facts)+".", actor, {x: ROOMS[dest], y: ROOMS[dest]}, dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            model = load_dynamics(args.root/"averaged"/f"model.{seed}.pt")
            reader = load_reader(args.root/"dynamic"/f"event.{seed}.pt")
            for i, (story, actor, goals, dest) in enumerate(stories()):
                record = dict(seed=seed, episode=i, story=story, goals=goals)
                try:
                    task = parse_task(reader, model, story, actor, goals, {}, 5)
                    clean = execute(Search(task, model, Experience()), DeliveryWorld(task, i, "certain"))
                    block = next(s["context"] for s in clean["trace"] if s["context"].endswith("/loaded"))
                    jammed = execute(Search(task, model, Experience()), DeliveryWorld(task, i, "certain", block))
                    for name, r in [("clean", clean), ("jammed", jammed)]:
                        delivered = all(room_of(r["final"], task.names.index(x)) == len(task.names)+dest
                                        for x in goals)
                        record[name] = dict(success=r["success"] and delivered, steps=r["steps"],
                                            failures=r["failures"], switches=r["switched"])
                except (ValueError, StopIteration) as exc:
                    record["failure"] = str(exc) or "No loaded crossing"
                print(json.dumps(record), file=log)


if __name__ == "__main__":
    main()
