"""Train on alternative spans, then calibrate once per question on development data."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.hypotheses import features,verify
from model_core.inference import Session
from train.evidence_rank import predict


def fit(rows):
    x,y = [],[]
    for question,truth,items in rows:
        if items:
            x.append(features(question,items))
            y.extend(float(r["answer"]==truth and r["allowed"]) for r in items)
    x,y = torch.cat(x),torch.tensor(y)
    if not 0<y.sum()<len(y):
        raise ValueError("Need both supported and incorrect training spans")
    model = torch.nn.Linear(x.size(1),1)
    opt = torch.optim.Adam(model.parameters(),lr=.05)
    for _ in range(450):
        opt.zero_grad()
        cost = F.binary_cross_entropy_with_logits(model(x).flatten(),y,pos_weight=torch.tensor(30.))
        loss = cost + .0001*model.weight.square().sum()
        loss.backward()
        opt.step()
    return dict(coef=model.weight.detach()[0],bias=model.bias.item(),threshold=0.)


def evaluate(rows,weights):
    candidates = []
    oracle = 0
    for question,truth,items in rows:
        oracle += any(row["answer"]==truth for row in items)
        verdict = verify(question,items,weights)
        if verdict.bounds:
            candidates.append((verdict.score,verdict.render()["answer"]==truth))
    print(json.dumps(dict(n=len(rows),oracle=oracle,emitted=len(candidates),
                          exact=sum(hit for _,hit in candidates))),flush=True)
    return candidates


def calibrate(candidates,n):
    # F0.5 gives precision more weight. Include unanswered questions in recall.
    def score(t):
        hits = [hit for value,hit in candidates if value>=t]
        return 1.25*sum(hits)/(.25*n+len(hits))
    return max([i/100 for i in range(1,101)],key=score)


def run(root):
    torch.set_num_threads(2)
    folder = root/"private"
    with Session(folder/"pca.pt",device="cuda") as s:
        torch.manual_seed(129)
        weights = fit(predict(s,root,0,depth=5))
        dev = predict(s,root,1,depth=5)
        weights["threshold"] = calibrate(evaluate(dev,weights),len(dev))
        print(weights["threshold"])
        evaluate(dev,weights)
        torch.save(weights,folder/"verifier.pt")
        evaluate(predict(s,root,2,depth=5),weights)


if __name__=="__main__":
    run(Path("train/runs"))
