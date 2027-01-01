"""Score both deployment policies on identical candidate tensors and fixed mismatches."""
from collections import Counter
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from model_core.reader import words
from model_core.reasoning import conflict,supports_relation
from model_core.workspace import decision
from scripts.index_check import evaluate
from train.joint import prepare,mix
from train.workspace import examples


@torch.inference_mode()
def report(session,rows,strict):
    counts = {"normal":Counter(),"strict":Counter()}
    for i in range(0,len(rows),32):
        mixed = mix(rows,i,32,32)
        x,q,p,_,_ = prepare(mixed,session.sp,session.device)
        trace,pairs = session.model(x,q,p,texts=[(t,s) for t,s,_ in mixed])
        winner,confidence = decision(trace,session.power)
        strong = decision(trace)[1]
        indices = pairs[torch.arange(len(mixed),device=pairs.device),winner]
        for (text,question,answer),(a,b),score,precise in zip(
                mixed,indices.tolist(),confidence.tolist(),strong.tolist()):
            tokens = words(text)
            bounds = tokens[a].start(),tokens[b].end()
            valid = (not conflict(question,text) and supports_relation(question,text,bounds)
                     and any(t.group().isalnum() for t in tokens[a:b+1]))
            for mode,accepted in [("normal",score>=session.model.threshold.item()),("strict",precise>=strict)]:
                count = counts[mode]
                count["positive" if answer else "negative"] += 1
                if accepted and valid:
                    if answer is None:
                        count["false_accept"] += 1
                    else:
                        count["accepted"] += 1
                        count["exact"] += text[slice(*bounds)]==answer
    return counts


if __name__=="__main__":
    root = Path("train/runs")
    folder = root/"joint"
    torch.set_num_threads(2)
    strict = torch.load(folder/"selected.pt",map_location="cpu",weights_only=True)["strict_threshold"]
    with Session(folder/"selected.pt",device="cuda") as session:
        rows = examples(root,session.sp)[2]
        random.Random(82).shuffle(rows)
        print(json.dumps(report(session,rows,strict)),flush=True)
        print(json.dumps(dict(independent=evaluate(session,root/"knowledge/examples.npz"))))
