"""Fit gap detection and per-action evidence yield. Select answer threshold on development."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.native_paths import Facts
from model_core.native_policy import route
from model_core.native_reader import literal
from model_core.native_votes import restore as votes,choose
from model_core.rediscovery import ACTIONS,alternatives,merge
from model_core.retry_policy import Controller,signals,recover
from train.native_policy import load


def records(folder,part):
    with (folder/f"retry-{part}.jsonl").open(encoding="utf8") as f:
        for (q,truth,trace),(query,branches) in zip(load(folder,part),map(json.loads,f),strict=True):
            if q!=query:
                raise ValueError("Stale retry records")
            yield q,truth,trace,branches


def present(trace,truth):
    return any(literal(d["context"],a) for d in trace["docs"] for a in truth)


def training(rows,voter):
    x,y = [],[]
    for _,truth,trace,branches in rows:
        x.append(signals(trace,voter)[0])
        absent = not present(trace,truth)
        y.append([absent]+[absent and present(branches[k],truth) for k in ACTIONS])
    return torch.stack(x),torch.tensor(y,dtype=torch.float32)


def fit(x,y):
    torch.manual_seed(331)
    net = Controller().cuda()
    x,y = x.cuda(),y.cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.04)
    for _ in range(100):
        loss = F.binary_cross_entropy_with_logits(net(x),y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return net.cpu().eval()


@torch.inference_mode()
def calibrate(rows,voter,net,initial,facts):
    paths = []
    for q,truth,trace,branches in rows:
        if route(q,facts) is not None or choose(trace,voter,initial)["answer"] is not None:
            continue
        result = recover(trace,voter,net,1.,initial,branches.get,alternatives(q,trace))
        trials = []
        for step in result["recovery"]["attempts"]:
            trace = merge(trace,branches[step["action"]])
            if step["added"]:
                item = choose(trace,voter,0.)
                trials.append((item["search"].get("score",0.),item["answer"] in truth))
        paths.append(trials)
    def quality(t):
        kept = [next((hit for p,hit in row if p>=t),None) for row in paths]
        n = sum(x is not None for x in kept)
        hits = kept.count(True)
        return 5*hits-n,hits,-n
    t = max([i/100 for i in range(10,91,2)],key=quality)
    print("development retry",t,quality(t))
    return t


def run(root):
    torch.set_num_threads(2)
    folder = root/"native"
    voter,_ = votes(folder)
    initial = json.loads((folder/"budget.json").read_text())["threshold"]
    x,y = training(records(folder,"train"),voter)
    print("train",len(x),y.sum(0).tolist(),flush=True)
    net = fit(x,y)
    facts = Facts(root)
    try:
        cutoff = calibrate(records(folder,"dev"),voter,net,initial,facts)
    finally:
        facts.close()
    torch.save(dict(weights=net.state_dict(),threshold=cutoff,prior=float(y[:,0].mean())),
               folder/"retry.tmp")
    (folder/"retry.tmp").replace(folder/"retry.pt")


if __name__=="__main__":
    run(Path("train/runs"))
