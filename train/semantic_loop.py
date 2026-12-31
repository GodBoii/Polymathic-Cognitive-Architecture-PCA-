"""Train the joint retrieval and inference network and freeze development settings."""
from pathlib import Path
import json
import random

import torch

from model_core.semantic_loop import Meaning,objective

TASKS = ("qnli","mnli","span","direction","temporal","causal")


def dataset(folder,dev,device):
    parts = {}
    for task in TASKS:
        state = torch.load(folder/f"{task}-{int(dev)}.pt",map_location=device,weights_only=True)
        parts[task] = state["x"],state["y"],state["groups"]
    return parts


def support(rank,logits):
    return .5*(rank.sigmoid()+logits.softmax(1)[:,0])


def metrics(values,labels,groups,threshold=.5):
    positive = labels.eq(0)
    hit = (values>=threshold).eq(positive).float()
    n = int(groups.max())+1
    def best(mask):
        return values.new_full((n,),-1.).scatter_reduce_(0,groups,values.masked_fill(~mask,-1.),"amax")
    pos,neg = best(positive),best(~positive)
    paired = pos.ge(0)&neg.ge(0)
    return dict(n=len(values),correct=int(hit.sum()),paired=int(paired.sum()),
                preferred=int(((pos>neg)&paired).sum()))


@torch.inference_mode()
def validate(net,dev,reset=False):
    net.eval()
    result = {}
    for task,(x,y,g) in dev.items():
        scores = torch.cat([support(*net(batch,reset=reset)) for batch in x.split(256)])
        result[task] = metrics(scores,y,g)
    return result


def train(folder):
    torch.manual_seed(913)
    torch.set_num_threads(2)
    rng = random.Random(913)
    net = Meaning().cuda()
    train = dataset(folder,False,"cuda")
    dev = dataset(folder,True,"cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=.0025,fused=True)
    blocks = []
    for task,(x,y,g) in train.items():
        # Never split a prompt's candidate set at a batch boundary.
        offsets = g.bincount().cumsum(0).tolist()
        start = 0
        for end in offsets:
            if end-start>=224:
                blocks.append((task,start,end))
                start = end
        if start<len(g):
            blocks.append((task,start,len(g)))
    best = -1
    for epoch in range(3):
        rng.shuffle(blocks)
        net.train()
        total = 0.
        for i,(task,start,end) in enumerate(blocks):
            x,y,g = [v[start:end] for v in train[task]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                rank,logits = net(x)
            loss = objective(rank.float(),logits.float(),y,g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
            if (i+1)%300==0:
                print(epoch+1,i+1,len(blocks),float(total)/(i+1),flush=True)
        report = validate(net,dev)
        value = sum(m["correct"]/m["n"] for m in report.values())
        print(json.dumps(dict(epoch=epoch+1,report=report)),flush=True)
        if value>best:
            best = value
            torch.save(dict(weights=net.state_dict(),epoch=epoch+1),folder/"meaning.tmp")
            (folder/"meaning.tmp").replace(folder/"meaning.pt")
    net.load_state_dict(torch.load(folder/"meaning.pt",weights_only=True)["weights"])
    print("reset",json.dumps(validate(net,dev,True)),flush=True)
    print("peak memory",torch.cuda.max_memory_allocated())


if __name__=="__main__":
    train(Path("train/runs/meaning"))
