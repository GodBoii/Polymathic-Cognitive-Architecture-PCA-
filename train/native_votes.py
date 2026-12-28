"""Fit a regularized source-voting policy on successful and failed native trajectories."""
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from model_core.native_votes import Votes,pool
from train.native_policy import load


def prepare(rows):
    data,valid,targets,hits = [],[],[],[]
    for q,answers,trace in rows:
        options,x = pool(trace)
        data.append(x)
        valid.append(torch.arange(len(x))<len(options))
        gold = set(map(normalize,answers))
        target = [normalize(o["answer"]) in gold for o in options]
        targets.append(target.index(True)+1 if any(target) else 0)
        hits.append(torch.tensor([o["answer"] in answers for o in options] or [False]))
    def pad(xs):
        return pad_sequence(xs,batch_first=True).cuda()
    return pad(data),pad(valid),torch.tensor(targets,device="cuda"),pad(hits)


@torch.no_grad()
def evaluate(net,data,threshold=None):
    x,valid,y,hits = data
    scores = net(x,valid).softmax(1)[:,1:]
    values,index = scores.max(1)
    correct = hits.gather(1,index[:,None]).flatten().tolist()
    values = values.tolist()
    def count(t):
        attempts = sum(v>=t for v in values)
        exact = sum(c and v>=t for c,v in zip(correct,values))
        return 5*exact-attempts,exact,-attempts
    if threshold is None:
        threshold = max([i/100 for i in range(5,91)],key=count)
    utility,n,neg = count(threshold)
    return dict(threshold=threshold,utility=utility,hits=n,attempts=-neg,top=sum(correct),
                oracle=int(hits.any(1).sum()))


def run(folder):
    torch.set_num_threads(2)
    torch.manual_seed(713)
    train,dev = [prepare(load(folder,p)) for p in ("train","dev")]
    x,valid,y,_ = train
    net = Votes().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.04)
    trials = []
    for i in range(400):
        cost = F.cross_entropy(net(x,valid),y,reduction="none")
        loss = (cost*(1+3*y.ne(0).float())).mean()+.0007*net.score.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i+1 in (50,100,200,400):
            report = evaluate(net,dev)
            print(i+1,report,flush=True)
            trials.append(dict(weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                               step=i+1,**report))
    state = max(trials,key=lambda r:(r["utility"],r["hits"]))
    torch.save(state,folder/"votes.tmp")
    (folder/"votes.tmp").replace(folder/"votes.pt")
    net.load_state_dict(state["weights"])
    print("chosen",state["step"],"positive trajectories",int(y.ne(0).sum()))
    for name in ("test","transfer"):
        print(name,evaluate(net,prepare(load(folder,name)),state["threshold"]))


if __name__=="__main__":
    run(Path("train/runs/native"))
