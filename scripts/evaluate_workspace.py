"""Measure final rendered answers and abstentions through the public session API."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from train.workspace import examples


def evaluate(session,rows):
    metrics = Counter()
    for i,(passage,question,reference) in enumerate(rows):
        other = rows[(i+len(rows)//2)%len(rows)][0]
        for kind,text in (("positive",passage),("negative",other)):
            if kind=="negative" and reference.casefold() in text.casefold():
                continue
            metrics[kind] += 1
            plan = session.plan(question,text)
            value = plan.render()["answer"]
            if value is not None:
                metrics[kind+"_accepted"] += 1
                if kind=="positive":
                    metrics["exact"] += int(value==reference)
                    metrics["wrong"] += int(value!=reference)
            else:
                metrics[kind+"_"+plan.reason] += 1
    return dict(metrics)


if __name__=="__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict",action="store_true")
    parser.add_argument("--bundle",type=Path,default=Path("train/runs/integrated/pca.pt"))
    args = parser.parse_args()
    with Session(args.bundle,device="cuda",strict=args.strict) as session:
        rows = examples(Path("train/runs"),session.sp)[2]
        random.Random(82).shuffle(rows)
        print(json.dumps(evaluate(session,rows)))
