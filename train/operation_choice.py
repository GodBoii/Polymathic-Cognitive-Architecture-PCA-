"""Learn from counterfactual search orders with a cost for each extra operation."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from model_core.operation_choice import Policy,choose


def training_rows(data):
    x,y = data["x"],data["y"]
    value = torch.where(y<0,0.,torch.where(y>0,1.,-.4))
    # Reordering body then title incurs a reconciliation query. Charge for that too.
    future = torch.stack((value[:,0],torch.maximum(value[:,1],value[:,3]-.04)-.04,
                          torch.maximum(value[:,2],value[:,3]-.08)-.04),1)
    alias = torch.stack((value[:,1],value[:,1]-2,value[:,3]-.04),1)
    body = torch.stack((value[:,2],value[:,3]-.08,value[:,2]-2),1)
    gains = torch.cat((future,alias,body))
    actions = gains.argmax(1)
    states = torch.arange(3).repeat_interleave(len(x))
    return x[:,0].repeat(3,1),torch.cat(list(x[:,:3].unbind(1))),states,actions


def fit(data):
    model = Policy()
    x,current,state,target = training_rows(data)
    weights = (target.bincount(minlength=3).float().clamp_min(1)).rsqrt()
    opt = torch.optim.AdamW(model.parameters(),lr=.006)
    for _ in range(300):
        idx = torch.randint(len(x),(256,))
        scores = model(x[idx],current[idx],state[idx])
        loss = F.cross_entropy(scores,target[idx],weight=weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(policy,data,cost):
    x,y = data["x"],data["y"]
    index = torch.arange(len(y))
    first = choose(policy,x[:,0],x[:,0],torch.zeros_like(index),cost)
    second = choose(policy,x[:,0],x[index,first],first,cost)
    both = (first!=0)&(second!=0)
    final = torch.where(both,3,first)
    outcome = y[index,final]
    return dict(n=len(y),first=first.bincount(minlength=3).tolist(),both=int(both.sum()),
                reconciled=int((both&(first==2)).sum()),attempts=int(outcome.ge(0).sum()),
                exact=int(outcome.eq(1).sum()),lost=int(((y[:,3]==1)&(outcome!=1)).sum()),
                gained=int(((y[:,3]!=1)&(outcome==1)).sum()))


def run(folder):
    torch.manual_seed(778)
    torch.set_num_threads(2)
    train,dev,test = [torch.load(folder/f"branches{i}.pt",weights_only=True) for i in range(3)]
    policy = fit(train)
    def utility(cost):
        stats = evaluate(policy,dev,cost)
        saved = stats["first"][0]+len(dev["y"])-stats["both"]-stats["reconciled"]
        return (5*stats["exact"]-stats["attempts"]-2*stats["lost"]+.012*saved,saved)
    cost = max([i/10 for i in range(-100,31)],key=utility)
    print(json.dumps(dict(cost=cost,dev=evaluate(policy,dev,cost))))
    torch.save(dict(weights=policy.state_dict(),cost=cost),folder/"choice.pt")
    print(json.dumps(dict(test=evaluate(policy,test,cost))))


if __name__=="__main__":
    run(Path("train/runs/private"))
