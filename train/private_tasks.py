"""Fit a local multi-label planner from restricted-vocabulary turn features only."""
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F


def partition(rows):
    groups = sorted({r[0] for r in rows})
    random.Random(76).shuffle(groups)
    held = set(groups[:max(1,len(groups)//5)])
    test = [r for r in rows if r[0] in held]
    blocked = {tuple(r[1]) for r in test}
    train = [r for r in rows if r[0] not in held and tuple(r[1]) not in blocked]
    if not train or not test:
        raise ValueError("Need nonoverlapping tasks across multiple threads")
    return train,test


def matrix(rows,schema):
    size = len(schema["v"])
    count = len(schema["actions"])
    x = torch.zeros(len(rows),size+1)
    y = torch.zeros(len(rows),count+size)
    for i,(_,prompt,response,actions,question) in enumerate(rows):
        for ids,cap in ((prompt,size),(response,size),(actions,count)):
            if any(type(idx)!=int or not 0<=idx<cap for idx in ids):
                raise ValueError("Invalid feature ID")
        x[i,prompt] = 1
        x[i,-1] = question
        y[i,actions] = 1
        y[i,[count+j for j in response]] = 1
    return x,y


def metrics(pred,y,threshold):
    selected = pred>=threshold
    hit = int((selected & y.bool()).sum())
    return dict(precision=hit/max(1,int(selected.sum())),recall=hit/max(1,int(y.sum())),
                brier=float((pred-y).square().mean()))


def fit(rows,schema):
    torch.manual_seed(96)
    torch.set_num_threads(1)
    train,test = partition(rows)
    x,y = matrix(train,schema)
    u,v = matrix(test,schema)
    width = len(schema["actions"])
    prior = y.mean(0).clamp(.01,.99)
    net = nn.Linear(x.size(1),y.size(1),bias=False)
    nn.init.zeros_(net.weight)
    opt = torch.optim.AdamW(net.parameters(),lr=.04)
    for _ in range(60):
        logits = net(x)+prior.logit()
        losses = F.binary_cross_entropy_with_logits(logits,y,reduction="none").mean(0)
        loss = losses[:width].mean()+losses[width:].mean()+.0008*net.weight.square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        # Smooth predictions toward the empirical frequency for this small local corpus.
        pred = .5*(net(u)+prior.logit()).sigmoid()+.5*prior
        base = prior.expand_as(pred)
        print(json.dumps(dict(train=len(train),test=len(test),train_threads=len({r[0] for r in train}),
                              test_threads=len({r[0] for r in test}))))
        for name,s,t in [("tools",slice(0,width),.5),("response_terms",slice(width,None),.25)]:
            print(json.dumps(dict(task=name,baseline=metrics(base[:,s],v[:,s],t),
                                  learned=metrics(pred[:,s],v[:,s],t))))
        for i,key in enumerate(schema["actions"]):
            print(json.dumps(dict(action=key,baseline=metrics(base[:,i],v[:,i],.5),
                                  learned=metrics(pred[:,i],v[:,i],.5))))
    return dict(schema=schema,weight=net.weight.detach(),prior=prior)


if __name__=="__main__":
    root = Path("train/runs/private")
    schema = json.loads((root/"schema.json").read_text())
    rows = [json.loads(line) for line in (root/"features.jsonl").read_text().splitlines()]
    artifact = fit(rows,schema)
    torch.save(artifact,root/"planner.tmp")
    (root/"planner.tmp").replace(root/"planner.pt")
