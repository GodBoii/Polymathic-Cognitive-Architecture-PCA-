"""Recover a policy from bounded memory alone, with a shuffled-feedback control."""
import argparse
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.self_practice import ProgressModel, Replay
from scripts.self_practice import DOMAINS, evaluate, make_task, signature, split


def fresh_cases():
    practice, tests = split()
    seen = {signature(t) for tasks in practice.values() for t in tasks}
    seen.update(signature(t) for cases in tests.values() for t in cases.values())
    fresh = {}
    for domain in DOMAINS:
        cases = {}
        for i in range(400000, 410000):
            task = make_task(i, domain)
            key = signature(task)
            if key not in seen:
                cases[i] = task
                seen.add(key)
            if len(cases) == 64:
                break
        if len(cases) != 64:
            raise ValueError("Insufficient fresh cases")
        fresh[domain] = cases
    return fresh


def rebuild(records, seed, shuffle):
    torch.manual_seed(seed)
    model = ProgressModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    if shuffle:
        features, rewards = zip(*records)
        rewards = list(rewards)
        random.Random(seed).shuffle(rewards)
        records = list(zip(features, rewards))
    Replay(0, seed).update(model, optimizer, records, steps=384)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs/self_practice"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests = fresh_cases()
    with (args.root/"offline.jsonl").open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            data = torch.load(args.root/f"replay.{seed}.pt", map_location="cpu", weights_only=True)
            online = ProgressModel()
            online.load_state_dict(data["state"])
            for mode, model in (("replay", online), ("heuristic", None),
                                ("shuffled", rebuild(data["records"], seed, True)),
                                ("rebuilt", rebuild(data["records"], seed, False))):
                evaluate(out, tests, seed, data["skills"], model, mode, "offline")


if __name__ == "__main__":
    main()
