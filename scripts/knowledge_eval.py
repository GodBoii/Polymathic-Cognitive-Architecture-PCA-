"""Per-language exact greedy token sequences and prompt-memory ablation."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline.omni_fetch import checksum
from scripts.omni_eval import load


@torch.inference_mode()
def measure(model, rows, starts):
    positions = torch.arange(rows.size(1), device=rows.device)
    prompt = rows.masked_fill(positions >= starts[:, None], 3)[:, :int(starts.max())]
    target = rows[:, 1:].masked_fill((positions[1:] < starts[:, None]) | rows[:, 1:].eq(3), -100)
    memory = model.question_memory(prompt)
    result = {}
    for key, context in [("full", memory), ("seed", None)]:
        logits = model.piece_logits(rows[:, :-1], context)
        result[key] = F.cross_entropy(logits.transpose(1, 2), target, reduction="sum").item()
        # A causal decoder follows the reference iff every greedy token matches, including EOS.
        matches = logits.argmax(2).eq(target) | target.eq(-100)
        result[key+"_exact"] = matches.all(1).sum().item()
    return dict(result, tokens=target.ne(-100).sum().item())


def report(args):
    torch.set_num_threads(2)
    model, meta, step, _ = load(args.checkpoint, args.device)
    if checksum(args.data) != meta["knowledge"]:
        raise ValueError("Knowledge data changed")
    with np.load(args.data) as data:
        ids, starts = data["ids"], data["starts"]
        codes, split = data["language"], data["split"]
    scores = {}
    for code in sorted(set(codes)):
        pool = np.flatnonzero((split == (2 if args.test else 1)) & (codes == code)).tolist()
        indices = random.Random(49).sample(pool, min(args.limit, len(pool)))
        totals = {}
        for i in range(0, len(indices), 8):
            ix = indices[i:i+8]
            batch = torch.tensor(ids[ix], device=args.device, dtype=torch.long)
            batch = batch[:, :int(batch.ne(3).sum(1).max())]
            values = measure(model, batch, torch.tensor(starts[ix], device=args.device))
            for key, value in values.items():
                totals[key] = totals.get(key, 0) + value
        scores[str(code)] = dict(n=len(indices), **totals)
    print(json.dumps(dict(step=step, split="test" if args.test else "dev", scores=scores)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("train/runs/knowledge/examples.npz"))
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.limit < 1:
        p.error("limit must be positive")
    report(a)
