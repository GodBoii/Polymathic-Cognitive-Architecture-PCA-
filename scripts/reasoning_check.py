"""Compare direct generation and candidate preference on held-out reasoning groups."""
import argparse
import json
from pathlib import Path
import random

import torch

from data_pipeline.reasoning_pairs import SOURCES, render
from model_core.inference import Session
from train.focused import contextual_batch


def held(folder, n=32):
    groups = {name: {} for name in SOURCES}
    with (folder/"reasoning.jsonl").open(encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            if item["split"] == 2:
                groups[item["source"]].setdefault(item["group"], item)
    return {name: random.Random(118).sample(list(pool.values()), min(n, len(pool)))
            for name, pool in groups.items()}


@torch.inference_mode()
def evaluate(session, cases):
    core = session.model.core
    rng = random.Random(241)
    correct = exact = ties = 0
    chance = 0.
    for item in cases:
        q, context, gold = render(item, rng, show_choices=False)
        options = item["options"]
        examples = [(q, context, answer) for answer in options]
        ids, labels = contextual_batch(session.sp, examples, "cpu")
        starts = labels.ne(-100).long().argmax(1)+1
        logits = core.piece_logits(ids[:, :-1], core.question_memory(ids[:, :int(starts[0])]))
        costs = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        costs = costs.sum(1)/labels.ne(-100).sum(1) + .35*costs[:, int(starts[0])-1]
        i = options.index(gold)
        matches = (logits[i].argmax(1) == labels[i]) | labels[i].eq(-100)
        exact += int(matches.all())
        best = costs == costs.min()
        ties += int(best.sum() > 1)
        correct += int(best[i] and best.sum() == 1)
        chance += 1/len(options)
    return dict(n=len(cases), direct=exact, ranked=correct, ties=ties, random_expected=round(chance, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(2)
    groups = held(Path("train/runs/foundation"))
    for path in parser.parse_args().paths:
        with Session(path, device="cpu") as session:
            for name, cases in groups.items():
                print(path.name, name, json.dumps(evaluate(session, cases)), flush=True)
