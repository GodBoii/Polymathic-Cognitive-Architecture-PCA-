"""Train a small QA-specific decoder on grouped MKQA training rows only."""
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from model_core.recall import Recall


def tensors(root):
    with np.load(root/"knowledge/examples.npz") as d:
        ids, starts, codes, splits = (d[k] for k in ("ids","starts","language","split"))
    pos = np.arange(ids.shape[1])
    lengths = (ids!=3).sum(1)-starts
    def select(mask):
        return np.flatnonzero(mask & (splits==0) & (lengths<=40)).tolist()
    pools = [select(codes=="en"), select((codes!="reading") & (codes!="en"))]
    prompt = np.where(pos < starts[:,None], ids, 3)
    labels = np.take_along_axis(ids, np.minimum(starts[:,None]+pos, 255), 1)
    labels[pos >= lengths[:,None]] = 3
    return pools, codes, splits, tuple(torch.from_numpy(a) for a in (prompt,labels))


def batch(data, ix):
    def trim(t):
        x = t[ix]
        return x[:, :int(x.ne(3).sum(1).max())].to("cuda", dtype=torch.long)
    return tuple(trim(t) for t in data)


@torch.inference_mode()
def evaluate(model, data, indices, controls=False):
    model.eval()
    results = {}
    for ix in (indices[i:i+64] for i in range(0,len(indices),64)):
        x, y = batch(data, ix)
        prefix = F.pad(y[:, :-1], (1,0), value=1)
        state, keys, _ = model.think(x)
        modes = {"full": (x,state,keys)}
        if controls:
            modes["one"] = (x,model.think(x, limit=1)[0],keys)
            modes["shuffled"] = (x.roll(1,0),state.roll(1,0),keys.roll(1,0))
        for name, args in modes.items():
            logits = model.decode(*args, prefix)[0]
            correct = logits.argmax(-1).eq(y) | y.eq(3)
            record = results.setdefault(name, dict(n=0,exact=0,first=0,cost=0.))
            record["n"] += len(x)
            record["exact"] += int(correct.all(1).sum())
            record["first"] += int(correct[:,0].sum())
            record["cost"] += float(F.nll_loss(logits.transpose(1,2), y, ignore_index=3, reduction="sum"))
    return results


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(14)
    rng = random.Random(14)
    pools, codes, parts, data = tensors(root)
    model = Recall().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.004, fused=True)
    dev = np.flatnonzero((codes=="en") & (parts==1))
    path = root/"recovery/recall.pt"
    path.parent.mkdir(exist_ok=True)
    best = None
    for epoch in range(12):
        model.train()
        rng.shuffle(pools[0])
        for i in range(0,len(pools[0]),48):
            ix = pools[0][i:i+48]+rng.sample(pools[1], 48)
            opt.zero_grad(set_to_none=True)
            loss = model(*batch(data, ix))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        report = evaluate(model,data,dev)["full"]
        print(json.dumps(dict(epoch=epoch+1,dev=report)),flush=True)
        score = report["exact"], -report["cost"]
        if best is None or score > best:
            best = score
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    model.load_state_dict(torch.load(path,weights_only=True))
    for group, ix in [("seen",pools[0][:512]), ("english",np.flatnonzero((codes=="en") & (parts==2))),
                      ("all",np.flatnonzero((codes!="reading") & (parts==2)))]:
        print(json.dumps({group:evaluate(model,data,ix,True)}),flush=True)


if __name__ == "__main__":
    train(Path("train/runs"))
