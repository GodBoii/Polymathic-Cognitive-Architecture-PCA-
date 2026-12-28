"""Compare source-local cues across the union of lexical and semantic trajectories."""
from collections import defaultdict
import re

import torch
from torch import nn

from data_pipeline.evidence import normalize
from model_core.library import terms


def describe(trace,row):
    d = trace["docs"][row["document"]]
    value = row["answer"]
    lo,hi = row["bounds"]
    context = d["context"]
    title = set(terms(d["title"]))
    anchors = set(trace["anchors"])
    nearby = context[max(0,lo-95):hi+95]
    before = context[max(0,lo-60):lo]
    after = context[hi:hi+60]
    local = set(terms(nearby))
    cues = set(trace["cues"])
    names = set(terms(value))
    def recall(a,b):
        return len(a&b)/max(1,len(a))
    return row["features"]+[
        recall(anchors,title),recall(title,anchors),recall(anchors,local),
        recall(anchors,local|title),recall(names,title),recall(names,anchors),
        float(bool(cues & local)),float(bool(cues & set(terms(before)))),
        float(bool(cues & set(terms(after)))),float(d["lexical"] and d["semantic_top"]),
        float(bool(re.search(r"\bby\s*$",before,re.I))),float(bool(re.search(r"\bas\s*$",before,re.I))),
        float(bool(re.match(r"\s+as\b",after,re.I))),
        float(bool(re.match(r"\s+(?:is|was)\b",after,re.I))),
        float(len(value.split())==2),float(value[:1].isupper()),
        float(bool(re.fullmatch(r"\d{4}",value))),float(trace["role"]!="open")]


def pool(trace):
    groups = defaultdict(list)
    for item in trace["spans"]:
        groups[normalize(item["answer"])].append(item)
    rows,features = [],[]
    for group in groups.values():
        sources = {trace["docs"][s["document"]]["source"] for s in group}
        vectors = [describe(trace,s) for s in group]
        i = max(range(len(group)),key=lambda j:vectors[j][0])
        rows.append(group[i])
        features.append(vectors[i]+[max(col) for col in zip(*vectors)]+
                        [min(len(sources),4)/4,min(len(group),6)/6])
    return rows,torch.tensor(features or [[0.]*62],dtype=torch.float32)


class Votes(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(62,1)

    def forward(self,x,valid):
        return nn.functional.pad(self.score(x).squeeze(-1).masked_fill(~valid,-1e4),(1,0))


def restore(folder):
    state = torch.load(folder/"votes.pt",map_location="cpu",weights_only=True)
    model = Votes().eval()
    model.load_state_dict(state["weights"])
    return model,state["threshold"]


@torch.no_grad()
def choose(trace,net,threshold):
    rows,x = pool(trace)
    info = dict(role=trace["role"],anchors=trace["anchors"],alternatives=trace["cues"],
                articles=trace["articles"],passages=len(trace["docs"]),candidates=len(rows))
    if not rows:
        return dict(answer=None,reason="no eligible span",search=info)
    p = net(x[None],torch.ones(1,len(x),dtype=torch.bool)).softmax(1)[0]
    score,index = p[1:].max(0)
    info.update(score=float(score),null=float(p[0]))
    if score<threshold:
        return dict(answer=None,reason="insufficient support",search=info)
    row = rows[int(index)]
    d = trace["docs"][row["document"]]
    lo,hi = row["bounds"]
    if d["context"][lo:hi]!=row["answer"]:
        raise ValueError("Invalid source span")
    return dict(answer=row["answer"],source=d["source"],reason="historical passage estimate",
                article_span=[d["start"]+lo,d["start"]+hi],context=d["context"],search=info)
