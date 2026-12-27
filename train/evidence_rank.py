"""Fit evidence selection on training rows only, calibrate on development, then report test."""
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.inference import Session,preferred_bundle
from model_core.researcher import read,usable
from model_core.evidence_rank import evidence_features,choose
from scripts.knowledge_audit import questions
from data_pipeline.omni_fetch import checksum


def predict(session,root,part,*,depth=1):
    rows = [json.loads(line) for line in (root/f"library/retrieved-{part}.jsonl").read_text().splitlines()]
    outputs = [[] for _ in rows]
    pairs = [(i,(r["question"],d)) for i,r in enumerate(rows)
             for d in usable(r["question"],r["candidates"])]
    pairs.sort(key=lambda pair:len(pair[1][1]["context"]))
    for start in range(0,len(pairs),32):
        chunk = pairs[start:start+32]
        preds = read(session,[v for _,v in chunk],depth=depth)
        for (i,_),pred in zip(chunk,preds):
            outputs[i].extend([pred] if depth==1 else pred)
    truth = list(questions(root,session.sp,part))[:len(rows)]
    if any(q!=r["question"] for (q,_),r in zip(truth,rows,strict=True)):
        raise ValueError("Question order changed")
    return [(q,a,values) for (q,a),values in zip(truth,outputs)]


def fit(rows):
    x,y = [],[]
    for question,answer,items in rows:
        if items:
            x.append(evidence_features(question,items))
            y.extend(float(item["answer"]==answer) for item in items)
    x,y = torch.cat(x),torch.tensor(y)
    model = torch.nn.Linear(x.size(1),1)
    opt = torch.optim.Adam(model.parameters(),lr=.05)
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        cost = F.binary_cross_entropy_with_logits(model(x).flatten(),y,pos_weight=torch.tensor(12.))
        cost += .002*model.weight.square().sum()
        cost.backward()
        opt.step()
    print(json.dumps(dict(train=len(rows),candidates=len(y),positive=int(y.sum()))),flush=True)
    return dict(coef=model.weight.detach()[0],bias=float(model.bias.detach()[0]))


def metrics(rows,weights,threshold):
    counts = Counter(n=len(rows),correct=0,emitted=0)
    for question,answer,items in rows:
        plan = choose(question,items,weights,threshold)
        value = plan.render()["answer"]
        counts["emitted"] += value is not None
        counts["correct"] += value==answer
    return dict(counts,threshold=threshold)


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(72)
    path = preferred_bundle(root)
    with Session(path,device="cuda") as session:
        weights = fit(predict(session,root,0))
        dev = predict(session,root,1)
        reports = [metrics(dev,weights,i/20) for i in range(1,21)]
        # Penalize unsupported guesses, break ties by covering more verified matches.
        def value(row):
            return 1.25*row["correct"]-.25*row["emitted"],row["correct"]
        selected = max(reports,key=value)
        print(json.dumps(dict(dev=selected,sweep=reports)),flush=True)
        threshold = selected["threshold"]
        weights.update(threshold=threshold,parent=checksum(path))
        folder = root/"library"
        torch.save(weights,folder/"ranker.tmp")
        (folder/"ranker.tmp").replace(folder/"ranker.pt")
        print(json.dumps(dict(test=metrics(predict(session,root,2),weights,threshold))),flush=True)


if __name__=="__main__":
    train(Path("train/runs"))
