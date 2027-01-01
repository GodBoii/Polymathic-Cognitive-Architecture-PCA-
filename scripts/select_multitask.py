"""Select QA confidence on the original development split, after multitask optimization."""
import json
from pathlib import Path
import random

import torch

from model_core.contrast import adjust_batch
from model_core.inference import Session
from model_core.workspace import decision
from train.joint import mix,prepare,shortlist
from train.workspace import examples
from train.calibrate_workspace import operating_point


@torch.inference_mode()
def choose(session,rows):
    records = []
    for i in range(0,len(rows),32):
        chunk = mix(rows,i,32,32)
        x,q,p,gold,pos = prepare(chunk,session.sp,session.device)
        trace,pairs,_,valid = session.model.analyze(x,q,p,texts=[(t,s) for t,s,_ in chunk])
        trace = adjust_batch(trace,session.model.contrast,session.contrast_scale,
                             [(t,s) for t,s,_ in chunk],pairs)
        winner,score = decision(trace,session.power)
        exact = shortlist(gold,pairs,valid).gather(1,winner[:,None]).flatten()
        records.append(torch.stack((score,decision(trace)[1],exact,pos),1))
    score,strict,hit,pos = torch.cat(records,0).T
    hit,pos = hit.bool(),pos.bool()
    grid = torch.arange(1,1001,device=session.device)/1000
    emitted = score[:,None]>=grid
    valid = emitted[~pos].float().mean(0)<=.02
    if not valid.any():
        raise ValueError("No threshold satisfies the mismatch budget")
    correct = (emitted&hit[:,None]).sum(0)
    threshold = grid[correct.masked_fill(~valid,-1).argmax()].item()
    strict_threshold = operating_point(strict,hit,pos)
    print(json.dumps(dict(threshold=threshold,strict=strict_threshold,ranked=int(hit.sum()),
                          correct=int((hit&(score>=threshold)).sum()),wrong_passage=int((score[~pos]>=threshold).sum()))))
    return threshold,strict_threshold


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    folder = root/"private"
    with Session(folder/"selected.pt",device="cuda") as session:
        rows = examples(root,session.sp)[1]
        random.Random(82).shuffle(rows)
        threshold,strict = choose(session,rows)
    del session
    state = torch.load(folder/"selected.pt",map_location="cpu",weights_only=True)
    state["model"]["threshold"].fill_(threshold)
    state["selection"][-1] = threshold
    state["strict_threshold"] = strict
    torch.save(state,folder/"pca.tmp")
    (folder/"pca.tmp").replace(folder/"pca.pt")
