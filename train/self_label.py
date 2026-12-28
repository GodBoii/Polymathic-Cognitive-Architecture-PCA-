"""Hide half the training labels and compare supervised replay against pseudo-label updates."""
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.evidence_loop import distribution
from train.evidence_loop import batch,fit,assess


@torch.no_grad()
def propose(net,x,valid):
    score,index = distribution(net,x,valid,2).max(1)
    best = x[torch.arange(len(x),device=x.device),index]
    # Only accept an answer supported by PCA or at least two source URLs.
    accept = (score>=.45) & ((best[:,9]>0)|(best[:,10]>=.4))
    return accept,index+1


def update(parent,base,hidden,replay):
    model = deepcopy(parent)
    x,valid,y,_ = base
    u,mask = hidden
    accept,pseudo = propose(parent,u,mask)
    if not accept.any():
        raise ValueError("No supported predictions")
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(40):
        loss = F.cross_entropy(F.pad(model(x,valid,2),(1,0)),y)
        if not replay:
            loss = loss+.12*F.cross_entropy(F.pad(model(u[accept],mask[accept],2),(1,0)),pseudo[accept])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return model.eval()


def run(folder):
    torch.set_num_threads(2)
    def load(i):
        return json.loads((folder/f"expert{i}.json").read_text(encoding="utf8"))
    rows = load(0)
    base = batch(rows[::2],"cuda")
    hidden = batch(rows[1::2],"cuda")
    dev,test = (batch(load(i),"cuda") for i in (1,2))
    for seed in (17,31,53):
        parent = fit(base,2,seed)
        keep,guess = propose(parent,*hidden[:2])
        threshold = assess(parent,dev,2)["threshold"]
        models = [parent,update(parent,base,hidden[:2],True),update(parent,base,hidden[:2],False)]
        print(seed,"proposed",int(keep.sum()),"normalized correct",int((keep & guess.eq(hidden[2])).sum()))
        for model in models:
            print("old top",assess(model,base,2,threshold)["top"],"test",assess(model,test,2,threshold))


if __name__=="__main__":
    run(Path("train/runs/private"))
