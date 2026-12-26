"""Measure autonomous QA without supplying reference passages or answer pieces."""
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from model_core.inference import Session


def evaluate(session,path):
    with np.load(path) as data:
        ix = np.flatnonzero((data["split"]==2) & (data["language"]=="en"))
        ids,starts = data["ids"][ix],data["starts"][ix]
    counts = dict(n=len(ix),accepted=0,exact=0,stored=0)
    for sequence,start in zip(ids,starts):
        row = sequence.tolist()
        prompt = session.sp.decode(row[:start])
        question = prompt.removeprefix("Question: ").removesuffix(" Answer:")
        result = session.plan(question).render()
        answer = result["answer"]
        if answer is not None:
            counts["accepted"] += 1
            counts["stored"] += int(result["method"]=="stored fact")
            counts["exact"] += int(answer==session.sp.decode(row[start:row.index(2)]))
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,default=Path("train/runs/integrated/pca.pt"))
    args = parser.parse_args()
    with Session(args.bundle) as session:
        print(json.dumps(evaluate(session,Path("train/runs/knowledge/examples.npz"))))
