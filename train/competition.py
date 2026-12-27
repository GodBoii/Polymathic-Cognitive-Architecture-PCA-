"""Contrast correct answers against the hardest wrong candidate in each question."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.competition import analyze,judge
from train.hypotheses import calibrate


def merged(folder,part):
    old,new = [torch.load(folder/f"{prefix}{part}.pt",weights_only=True) for prefix in ("spans","english")]
    for (q,a,base),(p,b,extra) in zip(old,new,strict=True):
        if (q,a)!=(p,b):
            raise ValueError("Mismatched caches")
        yield q,a,base+extra


def fit(rows,models,margin_weight):
    groups,features,targets = [],[],[]
    for i,(q,a,items) in enumerate(rows):
        if items:
            x,checked = analyze(q,items,models)
            features.append(x)
            targets.extend(r["answer"]==a and r["allowed"] for r in checked)
            groups.extend([i]*len(items))
    x,y,ix = torch.cat(features).cuda(),torch.tensor(targets,device="cuda"),torch.tensor(groups,device="cuda")
    print(json.dumps(dict(spans=len(y),positive=int(y.sum()))),flush=True)
    head = torch.nn.Linear(x.size(1),1,device="cuda")
    opt = torch.optim.AdamW(head.parameters(),lr=.04)
    for _ in range(350):
        scores = head(x).flatten()
        hardest = scores.new_full((max(groups)+1,),-1e4)
        hardest = hardest.scatter_reduce(0,ix[~y],scores[~y],"amax")
        pairwise = F.softplus(hardest[ix[y]]-scores[y]).mean()
        loss = F.binary_cross_entropy_with_logits(scores,y.float(),pos_weight=scores.new_tensor(30.))
        loss = loss + margin_weight*pairwise + .0003*head.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    models.update(coef=head.weight.detach().cpu()[0],bias=head.bias.item(),threshold=0.)


def check(rows,models):
    candidates = []
    for q,a,items in rows:
        result = judge(q,items,models)
        if result.bounds:
            candidates.append((result.score,result.render()["answer"]==a))
    return candidates


def run(root,ablate=False):
    torch.manual_seed(231)
    torch.set_num_threads(2)
    folder = root/"private"
    models = {k:torch.load(folder/f"{k}.pt",weights_only=True) for k in ("predicate","clauses")}
    fit(merged(folder,0),models,0. if ablate else .15)
    for part in (1,2):
        rows = list(merged(folder,part))
        scores = check(rows,models)
        if part==1:
            models["threshold"] = calibrate(scores,len(rows))
            if not ablate:
                torch.save(models,folder/"competition.pt")
        hits = [hit for score,hit in scores if score>=models["threshold"]]
        print(json.dumps(dict(part=part,n=len(rows),threshold=models["threshold"],
                              emitted=len(hits),exact=sum(hits))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablate",action="store_true",help="Remove the pairwise loss without saving weights")
    run(Path("train/runs"),parser.parse_args().ablate)
