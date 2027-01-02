"""Measure independent answers, first errors and sensitivity to question memory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from model_core.inference import Session
from scripts.focused_check import english
from scripts.supplement_check import held


def samples(root, sp):
    with np.load(root/"knowledge/examples.npz") as data:
        ix = np.flatnonzero((data["language"]=="en") & (data["split"]==0))
        ids, starts = data["ids"][ix], data["starts"][ix]
    with np.load(root/"foundation/nq-train.npz") as data:
        seen = {tuple(row[k:np.argmax(row==2)]) for row,k in zip(data["ids"], data["starts"])}
    seen.update(tuple(row[k:np.argmax(row==2)]) for row,k in zip(ids, starts))
    ix = random.Random(711).sample(range(len(ids)), 128)
    return seen, dict(train=(torch.tensor(ids[ix]).long(), torch.tensor(starts[ix]).long()),
                      english=english(root), nq=held(root/"foundation", "nq", sp))


@torch.inference_mode()
def report(core, seen, rows, starts):
    totals = Counter()
    first = Counter()
    for ids, offsets in zip(rows.split(16), starts.split(16), strict=True):
        ids = ids[:, :int(ids.ne(3).sum(1).max())]
        pos = torch.arange(ids.size(1))
        prompt = ids.masked_fill(pos >= offsets[:, None], 3)[:, :int(offsets.max())]
        target = ids[:, 1:].masked_fill((pos[1:] < offsets[:, None]) | ids[:, 1:].eq(3), -100)
        memory = core.question_memory(prompt)
        totals["tokens"] += int(target.ne(-100).sum())
        for mode, state in (("full",memory), ("wrong_memory",memory.roll(1,0)), ("seed",None)):
            logits = core.piece_logits(ids[:, :-1], state)
            costs = F.cross_entropy(logits.transpose(1,2), target, reduction="none")
            totals[mode] += float(costs.sum())
            if mode != "full":
                continue
            predicted = logits.argmax(2)
            for row,k,guess in zip(ids, offsets, predicted, strict=True):
                answer = row[k:row.eq(2).nonzero()[0,0]]
                hypothesis = guess[k-1:k+len(answer)]
                exact = torch.equal(hypothesis, row[k:k+len(answer)+1])
                first[int(hypothesis[0])] += 1
                totals["first_correct"] += int(hypothesis[0] == answer[0])
                totals["content_correct"] += int(torch.equal(hypothesis[:-1], answer))
                totals["exact"] += int(exact)
                group = "seen" if tuple(answer.tolist()) in seen else "unseen"
                totals[group] += 1
                totals[group+"_exact"] += int(exact)
                totals["short"] += int(len(answer) <= 3)
                totals["short_exact"] += int(len(answer) <= 3 and exact)
    for k in ("full", "wrong_memory", "seed"):
        totals[k] = round(totals[k]/totals["tokens"], 4)
    return dict(n=len(rows), distinct_starts=len(first), common=first.most_common(3), **totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(2)
    for path in parser.parse_args().paths:
        with Session(path, device="cpu") as s:
            seen, groups = samples(Path("train/runs"), s.sp)
            print(path.name, "prompt gate", float(s.model.core.prompt_gate.detach().sigmoid()), flush=True)
            for name, batch in groups.items():
                print(name, json.dumps(report(s.model.core, seen, *batch)), flush=True)
