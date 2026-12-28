"""Fit on MKQA training questions only. Choose thresholds and pass count on development."""
from pathlib import Path
import json

import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from model_core.evidence_loop import Comparison, distribution, group


def batch(rows,device):
    features,targets,exact = [],[],[]
    for q,truth,_,entries in rows:
        choices,x = group(entries)
        hits = [normalize(r["answer"]) == normalize(truth) for r in choices]
        features.append(x)
        targets.append(hits.index(True)+1 if any(hits) else 0)
        exact.append(torch.tensor([r["answer"] == truth for r in choices],dtype=torch.bool))
    x = pad_sequence(features,batch_first=True).to(device)
    valid = torch.arange(x.size(1))[None,:] < torch.tensor(list(map(len,features)))[:,None]
    return x,valid.to(device),torch.tensor(targets,device=device),pad_sequence(exact,batch_first=True).to(device)


def fit(data,passes,seed):
    x,valid,target,_ = data
    torch.manual_seed(seed)
    net = Comparison().to(x.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.012)
    for _ in range(100):
        scores = net(x,valid,passes)
        loss = torch.nn.functional.cross_entropy(torch.nn.functional.pad(scores,(1,0)),target,
                                                  reduction="none")
        cost = (loss*(1+target.ne(0).float()*2)).mean()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


@torch.no_grad()
def assess(net,data,passes,threshold=None,blind=False):
    x,valid,_,exact = data
    if blind:
        x = x.clone()
        x[:,:,9] = 0
    probs = distribution(net,x,valid,passes)
    score,index = probs.max(1)
    hits = exact.gather(1,index[:,None]).flatten().tolist()
    values = score.tolist()
    def measure(t):
        attempts = sum(v>=t for v in values)
        n = sum(ok and v>=t for ok,v in zip(hits,values))
        return (4*n-attempts,n,-attempts)
    if threshold is None:
        threshold = max([i/100 for i in range(10,96,2)],key=measure)
    utility,n,neg = measure(threshold)
    return dict(threshold=threshold,utility=utility,hits=n,attempts=-neg,top=sum(hits))


def run(folder):
    torch.set_num_threads(2)
    def load(i):
        return json.loads((folder/f"expert{i}.json").read_text(encoding="utf8"))
    train,dev = load(0),load(1)
    assert not {r[0] for r in train} & {r[0] for r in dev}
    a,b = batch(train,"cuda"),batch(dev,"cuda")
    trials = []
    for seed in (17,31,53):
        for passes in (0,2):
            net = fit(a,passes,seed)
            report = assess(net,b,passes)
            trials.append((net,passes,seed,report))
            print("dev",passes,seed,report,flush=True)
    winner = max(trials,key=lambda t:(t[-1]["utility"],t[-1]["hits"],-t[1]))
    net,depth,seed,report = winner
    state = dict(weights=net.state_dict(),passes=depth,seed=seed,threshold=report["threshold"])
    torch.save(state,folder/"comparison.tmp")
    (folder/"comparison.tmp").replace(folder/"comparison.pt")
    rows = load(2)
    assert not {r[0] for r in train+dev} & {r[0] for r in rows}
    test = batch(rows,"cuda")
    print("chosen",depth,seed,report)
    for net,passes,seed,report in trials:
        print("test",passes,seed,assess(net,test,passes,report["threshold"]))
    print("without PCA agreement",assess(winner[0],test,depth,state["threshold"],True))
    print("audit",torch.tensor([r[2] for r in rows]).sum(0).tolist(),
          "new normalized",int(test[2].ne(0).sum()),"literal",int(test[3].any(1).sum()))


if __name__=="__main__":
    run(Path("train/runs/private"))
