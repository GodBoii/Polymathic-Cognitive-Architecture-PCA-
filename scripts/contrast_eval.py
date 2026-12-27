"""Paired evaluation on new passages, plus a controlled entity swap test."""
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from scripts.independent_qa import evaluate,sample
from train.workspace import examples


def swaps():
    rng = random.Random(52)
    names = ["Anya","Mia","Ada","Jim","Cole","Ava","Ben","Alex","Rita","Paris"]
    cities = ["Boston","Denver","Chennai","London","Oslo","Mumbai","Delhi","Bristol"]
    rows = []
    for _ in range(64):
        a,b = rng.sample(names,2)
        u,v = rng.sample(cities,2)
        for x,y in ((u,v),(v,u)):
            passage = f"{a} was born in {x}. {b} was born in {y}."
            rows.append((passage,f"Where was {a} born?",{x}))
            rows.append((passage,f"Where was {b} born?",{y}))
    return rows


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    fresh = sample(root,fresh=True)
    testsets = dict(fresh=fresh,swaps=swaps())
    for folder in ("joint","contrast"):
        with Session(root/folder/"selected.pt",device="cuda") as session:
            if folder=="joint":
                rows = examples(root,session.sp)[2]
                random.Random(82).shuffle(rows)
                testsets["mismatch"] = [(rows[(i+len(rows)//2)%len(rows)][0],q,set())
                    for i,(_,q,a) in enumerate(rows)
                    if a.casefold() not in rows[(i+len(rows)//2)%len(rows)][0].casefold()]
            for name,rows in testsets.items():
                counts,hits = evaluate(session,rows)
                if name=="swaps":
                    counts["all_four"] = sum(all(hits[i:i+4]) for i in range(0,len(hits),4))
                print(json.dumps(dict(model=folder,group=name,**counts)),flush=True)
        del session
