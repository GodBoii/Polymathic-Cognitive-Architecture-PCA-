"""Compare one and three passes over the same offline evidence and deletion controls."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from model_core.loop_rank import LoopRank
from train.verified_choice import groups


def pack(records,head):
    x = pad_sequence([r[4] for r in records],batch_first=True)
    valid = torch.arange(x.size(1))[None,:]<torch.tensor([len(r[2]) for r in records])[:,None]
    hits = pad_sequence([torch.tensor([normalize(a)==normalize(r["answer"]) for r in rows])
                         for a,_,rows,*_ in records],batch_first=True)
    y = torch.where(hits.any(1),1+hits.float().argmax(1),0)
    prior = x@head["coef"]+head["bias"]
    return tuple(t.cuda() for t in (x,valid,prior,y))


def fit(data,rounds,seed):
    torch.manual_seed(seed)
    x,valid,prior,y = data
    model = LoopRank(x.size(-1)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(220):
        idx = torch.randint(len(x),(48,),device=x.device)
        trace = model(x[idx],valid[idx],prior[idx],rounds)
        target = y[idx]
        def cost(scores):
            logits = F.pad(scores,(1,0))
            loss = F.cross_entropy(logits,target,reduction="none")
            return (loss*(1+target.ne(0).float())).mean()
        loss = cost(trace[-1])+.05*(trace[-1][valid[idx]]-prior[idx][valid[idx]]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(data,model,depth):
    x,valid,prior,y = data
    if model is None:
        logits = prior.masked_fill(~valid,-torch.inf)
    else:
        logits = torch.cat([model(x[i:i+64],valid[i:i+64],prior[i:i+64],depth)[-1]
                            for i in range(0,len(x),64)])
    return logits.cpu()


def run(folder):
    torch.set_num_threads(2)
    state = torch.load(folder/"loop.pt",weights_only=True,map_location="cpu",mmap=True)
    train,dev,test = [[list(groups(folder,p,state,flag)) for flag in (False,True)] for p in (0,1,2)]
    data = pack(train[0]+train[1],state["arbitration"])
    models = {"linear":None}
    for depth in (1,3):
        models[depth] = fit(data,depth,173)
    def evaluate(split,model,depth):
        output = []
        for rows in split:
            logits = predict(pack(rows,state["arbitration"]),model,depth)
            stats = dict(n=len(rows),emitted=0,exact=0,lost=0)
            for scores,(a,first,opts,x,z,old) in zip(logits,rows,strict=True):
                from model_core.arbitration import select
                fixed = dict(state["arbitration"],coef=torch.ones(1),bias=0.)
                pred = select(first,opts,x,scores[:len(opts),None],old,fixed).render()["answer"]
                stats["emitted"] += pred is not None
                stats["exact"] += pred==a
                stats["lost"] += first.render()["answer"]==a and pred!=a
            output.append(stats)
        return output
    for depth,model in models.items():
        print(json.dumps(dict(depth=depth,dev=evaluate(dev,model,depth),
                              test=evaluate(test,model,depth))),flush=True)
    torch.save({str(k):m.cpu().state_dict() for k,m in models.items() if m is not None},folder/"rank_loops.pt")


if __name__=="__main__":
    run(Path("train/runs/private"))
