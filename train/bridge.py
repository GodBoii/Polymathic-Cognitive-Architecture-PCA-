"""Measure the incremental effect of frozen PCA memory on English answer decoding."""
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.omni_fetch import checksum
from model_core.recall import Recall
from scripts.omni_eval import load
from train.recall import batch, tensors


class Bridge(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(128,width)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,128), nn.Tanh(),
                                     nn.Linear(128,128))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, state, memory):
        scores = (memory @ self.query(state).unsqueeze(-1))/memory.size(-1)**.5
        return state + self.project((scores.softmax(1)*memory).sum(1))


@torch.no_grad()
def encode(model, x):
    # Remove the unconditioned seed before projection. Never pass answer pieces.
    return (model.question_memory(x)-model.latent_seed)/model.prompt_gate.sigmoid()


def predict(model, head, x, y, z):
    state, keys, _ = model.think(x)
    if z is not None:
        state = head(state,z)
    prefix = F.pad(y[:, :-1],(1,0),value=1)
    return model.decode(x,state,keys,prefix)[0]


@torch.no_grad()
def evaluate(model, head, data, cache, indices):
    result = {}
    for mode in ("base","paired","swapped"):
        exact = first = 0
        cost = 0.
        for i in range(0,len(indices),64):
            ix = indices[i:i+64]
            x,y = batch(data,ix)
            z = cache[ix] if mode!="base" else None
            if mode=="swapped":
                z = z.roll(1,0)
            logits = predict(model,head,x,y,z)
            match = logits.argmax(-1).eq(y) | y.eq(3)
            exact += int(match.all(1).sum())
            first += int(match[:,0].sum())
            cost += float(F.nll_loss(logits.transpose(1,2),y,ignore_index=3,reduction="sum"))
        result[mode] = dict(exact=exact,first=first,cost=cost,n=len(indices))
    return result


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(31)
    rng = random.Random(31)
    path = root/"continual/latest.pt"
    pca,meta,_,_ = load(path,"cuda")
    _, codes, parts, rows = tensors(root)
    english = (codes=="en").nonzero()[0]
    data = tuple(row[english] for row in rows)
    train_ids,dev,test = [(parts[english]==i).nonzero()[0].tolist() for i in range(3)]
    cache = torch.cat([encode(pca,batch(data,range(i,min(i+64,len(english))))[0])
                       for i in range(0,len(english),64)])
    del pca
    folder = root/"recovery"
    model = Recall()
    model.load_state_dict(torch.load(folder/"recall.pt", map_location="cpu", weights_only=True))
    model.cuda().eval().requires_grad_(False)
    # cuDNN needs a training forward to retain the GRU input gradients.
    # This single-layer decoder has no dropout. All its weights stay frozen.
    model.decoder.train()
    head = Bridge(meta["width"]).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.002)
    best = float("inf")
    for epoch in range(6):
        rng.shuffle(train_ids)
        for i in range(0,len(train_ids),64):
            ix = train_ids[i:i+64]
            x,y = batch(data,ix)
            logits = predict(model,head,x,y,cache[ix])
            cost = F.nll_loss(logits.transpose(1,2),y,ignore_index=3)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        dev_scores = evaluate(model,head,data,cache,dev)
        print(json.dumps(dict(epoch=epoch+1,dev=dev_scores)),flush=True)
        if dev_scores["paired"]["cost"] < best:
            best = dev_scores["paired"]["cost"]
            selected = {k:v.cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(selected)
    torch.save(dict(weights=selected,parent=checksum(path),decoder=checksum(folder/"recall.pt")),
               folder/"bridge.pt")
    print(json.dumps(dict(test=evaluate(model,head,data,cache,test))))


if __name__=="__main__":
    train(Path("train/runs"))
