"""Self-practice on a stream of three delivery environments."""
import argparse
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.hierarchical_planner import location
from model_core.planning_policy import mine_skills
from model_core.self_practice import ProgressModel, Replay, attempt
from scripts.check_layout_transfer import signature
from scripts.delivery_world import DeliveryWorld
from scripts.planning_dataset import make_task, primitive_successors

DOMAINS = ("ring", "line", "star")
MODES = ("recent", "replay", "novelty")


def discover(tasks, seed):
    rng = random.Random(seed)
    episodes = []
    for task in tasks:
        state = start = task.initial
        world = DeliveryWorld(task, seed, "certain")
        segment, episode = [], []
        for _ in range(task.budget):
            action, _ = rng.choice(list(primitive_successors(task, state)))
            state, _ = world(state, action)
            segment.append(action)
            if action.verb == "drop":
                if location(state, action.arg) != location(start, action.arg):
                    episode.append(tuple(segment))
                segment, start = [], state
        episodes.append(episode)
    skills = mine_skills(episodes)
    if not skills:
        raise RuntimeError("Exploration yielded no reusable displacements")
    return skills


def split(size=64):
    practice = {d: [make_task(200000+i, d) for i in range(256)] for d in DOMAINS}
    excluded = {signature(t) for tasks in practice.values() for t in tasks}
    tests = {}
    for domain in DOMAINS:
        cases = {}
        for i in range(300000, 310000):
            task = make_task(i, domain)
            key = signature(task)
            if key not in excluded:
                cases[i] = task
                excluded.add(key)
            if len(cases) == size:
                break
        if len(cases) != size:
            raise ValueError("Insufficient distinct held-out layouts")
        tests[domain] = cases
    return practice, tests


def evaluate(out, tests, seed, skills, model, mode, phase):
    totals = {}
    for domain, cases in tests.items():
        results = []
        for i, task in cases.items():
            success, records, trace = attempt(task, DeliveryWorld(task, seed*1000000+i),
                                               skills, model, heuristic=mode == "heuristic")
            results.append([i, int(success), len(trace), len(records)])
        totals[domain] = sum(r[1] for r in results)
        print(json.dumps(dict(seed=seed, mode=mode, phase=phase, domain=domain,
                              trials=results)), file=out, flush=True)
    print(seed, mode, phase, totals, flush=True)


def train(out, root, practice, tests, seed, skills, mode):
    torch.manual_seed(seed)
    model = ProgressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    replay = Replay(0 if mode == "recent" else 1024, seed)
    visits = {} if mode == "novelty" else None
    if mode == "recent":
        for baseline in ("initial", "heuristic"):
            evaluate(out, tests, seed, skills, model, baseline, "before")
    for domain, tasks in practice.items():
        solved = 0
        for offset in range(0, len(tasks), 8):
            batch = []
            for i in range(offset, offset+8):
                task = tasks[i]
                draw = seed*1000000+200000+i
                success, records, _ = attempt(task, DeliveryWorld(task, draw), skills, model,
                                               rng=random.Random(draw), visits=visits,
                                               epsilon=max(.10, .6-i/320))
                batch.extend(records)
                solved += success
            replay.update(model, optimizer, batch)
        print(json.dumps(dict(seed=seed, mode=mode, practice=domain, solved=solved,
                              seen=replay.seen, stored=len(replay.records))), file=out)
        evaluate(out, tests, seed, skills, model, mode, domain)
    torch.save(dict(state=model.state_dict(), skills=skills, records=replay.records,
                    seen=replay.seen, visits=visits), root/f"{mode}.{seed}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("train/runs/self_practice"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    practice, tests = split()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"results.jsonl").open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            skills = discover(practice["ring"], seed)
            print(json.dumps(dict(seed=seed, skills={" ".join(k): v for k,v in skills.items()})),
                  file=out)
            for mode in MODES:
                train(out, args.output, practice, tests, seed, skills, mode)


if __name__ == "__main__":
    main()
