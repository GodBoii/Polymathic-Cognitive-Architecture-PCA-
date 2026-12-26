"""Select rank fusion and acceptance separately on development, with fixed negative budgets."""
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from model_core.inference import Session
from train.calibrate_workspace import operating_point
from train.joint import mix,prepare,shortlist
from train.workspace import examples


@torch.no_grad()
def collect(session,rows):
    chunks = []
    for i in range(0,len(rows),32):
        x,q,p,gold,pos = prepare(mix(rows,i,32,32),session.sp,session.device)
        trace,pairs,dense,valid = session.model.analyze(x,q,p)
        scores,check,relation = trace[-1]
        proposal = dense.flatten(1).topk(32).values
        rank = (scores-.65*proposal-.2*F.logsigmoid(check))/.35
        chunks.append((rank,proposal,check,relation,shortlist(gold,pairs,valid),pos))
    return [torch.cat(col) for col in zip(*chunks)]


def fuse(rank,proposal,check,alpha,beta):
    return alpha*rank + (1-alpha)*proposal + beta*F.logsigmoid(check)


def evaluate(data,policy):
    rank,proposal,check,relation,gold,pos = data
    alpha,beta,power,threshold = policy
    best = fuse(rank,proposal,check,alpha,beta).argmax(1)
    idx = torch.arange(len(pos),device=rank.device)
    score = relation.sigmoid()*check[idx,best].sigmoid().pow(power)
    exact = gold[idx,best]
    if threshold is None:
        grid = torch.arange(1,1000,device=pos.device)/1000
        keep = score[:,None]>=grid
        correct = (keep&exact[:,None]).sum(0)
        valid = keep[~pos].float().mean(0)<=.02
        if not valid.any():
            return None
        threshold = float(grid[correct.masked_fill(~valid,-1).argmax()])
    keep = score>=threshold
    return dict(policy=[alpha,beta,power,threshold],ranked=int(exact.sum()),correct=int((keep&exact).sum()),
                wrong=int((keep&pos&~exact).sum()),false_accept=int((keep&~pos).sum()))


def select(data):
    # Choose ranking by exactness before rejection, then maximize recall at the mismatch budget.
    rank,proposal,check,relation,gold,pos = data
    choices = []
    for alpha in (0.,.15,.35,.5,.75,1.):
        for beta in (0.,.2,.5,1.):
            best = fuse(rank,proposal,check,alpha,beta).argmax(1)
            hits = int(gold.gather(1,best[:,None]).sum())
            choices.append((hits,alpha,beta))
    _,alpha,beta = max(choices)
    options = [evaluate(data,(alpha,beta,power,None)) for power in (.05,.1,.25,.5,.75,1.)]
    default = max((v for v in options if v),key=lambda v:(v["correct"],-v["wrong"]))
    winner = fuse(rank,proposal,check,alpha,beta).argmax(1)
    idx = torch.arange(len(pos),device=rank.device)
    strict = operating_point(relation.sigmoid()*check[idx,winner].sigmoid(),gold[idx,winner],pos)
    return default,evaluate(data,(alpha,beta,1.,strict))


def run(root):
    torch.set_num_threads(2)
    folder = root/"joint"
    with Session(folder/"pca.pt",device="cuda") as session:
        _,dev,test = examples(root,session.sp)
        del _
        for rows in [dev,test]:
            random.Random(82).shuffle(rows)
        default,strict = select(collect(session,dev))
        print(json.dumps(dict(dev=default,strict=strict)),flush=True)
        data = collect(session,test)
        print(json.dumps(dict(test=evaluate(data,default["policy"]),
                              strict=evaluate(data,strict["policy"]))),flush=True)
    del session
    state = torch.load(folder/"pca.pt",map_location="cpu",weights_only=True)
    state["selection"] = default["policy"]
    state["strict_threshold"] = strict["policy"][-1]
    state["model"]["threshold"].fill_(default["policy"][-1])
    torch.save(state,folder/"selected.tmp")
    (folder/"selected.tmp").replace(folder/"selected.pt")


if __name__=="__main__":
    run(Path("train/runs"))
