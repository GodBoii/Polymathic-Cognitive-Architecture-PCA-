"""Reward grounded trajectories and use failed searches to teach the null decision."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from model_core.native_policy import Policy,inputs


def load(folder,part):
    with (folder/f"{part}.jsonl").open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def prepare(rows,mode="semantic_top"):
    features,labels,exact,valid = [],[],[],[]
    for _,truth,trace in rows:
        options,x = inputs(trace,mode)
        features.append(x)
        gold = set(map(normalize,truth))
        hits = [normalize(o["answer"]) in gold for o in options]
        labels.append(1+hits.index(True) if any(hits) else 0)
        valid.append(torch.arange(len(x))<len(options))
        exact.append(torch.tensor([o["answer"] in truth for o in options] or [False]))
    def pad(items):
        return pad_sequence(items,batch_first=True).cuda()
    return pad(features),pad(valid),torch.tensor(labels,device="cuda"),pad(exact)


def fit(data,seed):
    torch.manual_seed(seed)
    x,mask,target,_ = data
    model = Policy().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.018)
    for _ in range(180):
        logits = model(x,mask)
        cost = F.cross_entropy(logits,target,reduction="none")
        loss = (cost*(1+3*target.ne(0).float())).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def results(net,data,threshold=None):
    x,mask,y,exact = data
    p = net(x,mask).softmax(1)
    best,index = p[:,1:].max(1)
    scores = torch.where(best>p[:,0],best,0.).tolist()
    correct = exact.gather(1,index[:,None]).flatten().tolist()
    def counts(t):
        hits = sum(hit and v>=t for hit,v in zip(correct,scores))
        attempts = sum(v>=t for v in scores)
        return 5*hits-attempts,hits,-attempts
    if threshold is None:
        threshold = max([i/100 for i in range(6,92,2)],key=counts)
    utility,hits,negative = counts(threshold)
    return dict(threshold=threshold,utility=utility,exact=hits,attempts=-negative,
                top=sum(correct),available=int(y.ne(0).sum()))


def run(folder):
    torch.set_num_threads(2)
    train,dev = [load(folder,p) for p in ("train","dev")]
    a,b = prepare(train),prepare(dev)
    print("successful training traces",int(a[2].ne(0).sum()))
    trials = []
    for seed in (113,127,139):
        net = fit(a,seed)
        metrics = results(net,b)
        print("dev",seed,metrics)
        trials.append((seed,metrics,net))
    seed,metrics,net = max(trials,key=lambda r:(r[1]["utility"],r[1]["exact"]))
    torch.save(dict(weights=net.cpu().state_dict(),seed=seed,threshold=metrics["threshold"]),
               folder/"policy.tmp")
    (folder/"policy.tmp").replace(folder/"policy.pt")
    net.cuda()
    print("selected",seed)
    for part in ("test","transfer"):
        rows = load(folder,part)
        for mode in ("lexical","semantic_top"):
            print(part,mode,results(net,prepare(rows,mode),metrics["threshold"]))


if __name__=="__main__":
    run(Path("train/runs/native"))
