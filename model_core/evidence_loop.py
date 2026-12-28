"""Compare candidate answers using independent source votes and repeated shared updates."""
from collections import defaultdict

import torch
from torch import nn

from data_pipeline.evidence import normalize


def group(entries):
    buckets = defaultdict(list)
    for row in entries:
        key = normalize(row["answer"])
        if key:
            buckets[key].append(row)
    choices, vectors = [], []
    for votes in buckets.values():
        best = max(votes, key=lambda r: r["features"][0])
        support = {v["source"] for v in votes}
        shared = max(v["features"][-1] for v in votes)
        choices.append(best)
        vectors.append(best["features"][:-1]+[shared, min(len(support),5)/5,
                       sum(v["features"][0] for v in votes)/len(votes)])
    return choices, torch.tensor(vectors, dtype=torch.float32).reshape(-1,12)


class Comparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(12,24)
        self.update = nn.Linear(48,24)
        self.score = nn.Linear(24,1)

    def forward(self, x, valid, passes):
        anchor = self.encode(x).tanh()
        state = anchor
        for _ in range(passes):
            scores = self.score(state).squeeze(-1).masked_fill(~valid,-1e4)
            summary = (scores.softmax(1).unsqueeze(-1)*state).sum(1,keepdim=True)
            state = anchor + self.update(torch.cat([state,summary.expand_as(state)],-1)).tanh()
        return self.score(state).squeeze(-1).masked_fill(~valid,-1e4)


def distribution(net, x, valid, passes):
    scores = net(x,valid,passes)
    return nn.functional.pad(scores,(1,0)).softmax(1)[:,1:]


@torch.inference_mode()
def pick(entries, net, passes, threshold):
    choices,x = group(entries)
    if not choices:
        return None
    prob = distribution(net,x[None],torch.ones(1,len(x),dtype=torch.bool),passes)
    score,idx = prob[0].max(0)
    return dict(choices[int(idx)],score=float(score)) if score >= threshold else None
