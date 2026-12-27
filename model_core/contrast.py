"""Score the clause and immediate neighbors of a proposed answer against its question."""
from collections import Counter
from functools import lru_cache
import re

import torch
from torch import nn

from model_core.reader import words
from model_core.reasoning import supports_relation


STOP = frozenset("a an the of for from by are in on at during was were been did does do has have had is to who whom what where when why which how many much and as it this that".split())
KINDS = ("who","when","where","how","why","which","what","year","name","number","many","first","last")
LINKS = ("in","of","by","from","to","for","at","on","and","a","the","was","is","as")


@lru_cache(maxsize=32000)
def stem(w):
    for ending in ("ies","ing","ed","es","s"):
        if len(w)>len(ending)+3 and w.endswith(ending):
            return w[:-len(ending)]+("y" if ending=="ies" else "")
    return w


def describe(text,question,pairs):
    raw = [w.group() for w in words(text)]
    lower = [s.casefold() for s in raw]
    tokens = list(map(stem,lower))
    q = [m.group().casefold() for m in words(question)]
    query = [stem(w) for w in q if w.isalnum() and w not in STOP]
    focus = set(query)
    freq = Counter(tokens)
    qtypes = [int(w in q) for w in KINDS]
    boundaries = [-1]+[i for i,w in enumerate(raw) if w in ".!?;"]+[len(raw)]
    left,right = [],[]
    for start,end in zip(boundaries,boundaries[1:]):
        for _ in range(start+1,end+1):
            left.append(start+1)
            right.append(end)
    def shape(i):
        if i<0 or i>=len(raw):
            return [0]*8
        w = raw[i]
        return [int(w[0].isupper()),int(w.isdigit()),int(w.isupper()),int(not w.isalnum()),
                int(lower[i] in STOP),int(tokens[i] in focus),int(len(w)==4 and w.isdigit()),min(1,len(w)/10)]
    shapes = [shape(i) for i in range(-1,len(raw)+1)]
    rows = []
    for a,b in pairs:
        if b>=len(tokens):
            a=b=0
        before = lower[a-1] if a else ""
        after = lower[b+1] if b+1<len(lower) else ""
        start,end = left[a],right[a]
        answer = tokens[a:b+1]
        prior = tokens[start:a]
        following = tokens[b+1:end]
        context = set(prior+following)
        row = [a/len(raw),(b-a)/16,int(b>=end),int(a==start),int(b+1==end),
               int(before in ("(", '"')),int(after in (")", '"')),int(after==","),
               sum(w in focus for w in answer)/len(answer),
               len(focus&context)/max(1,len(focus)),sum(1/freq[w] for w in focus&context)/4,
               int(any(w.isdigit() for w in answer)),int(any(w in ".!?;" for w in answer)),
               int(any(w in (",",":","and") for w in answer)),min(freq[tokens[a]],10)/10]
        for region in (prior[-3:],following[:3],prior[-10:],following[:10],prior,following):
            present = set(region)&focus
            row.extend((len(present)/max(len(focus),1),sum(1/freq[w] for w in present)/3,
                        int(bool(query) and query[-1] in present),int(bool(query) and query[0] in present)))
        row.extend(qtypes)
        row.extend(int(before==w) for w in LINKS)
        row.extend(int(after==w) for w in LINKS)
        for i in (a,a+1,b+1,b+2):
            row.extend(shapes[i])
        rows.append(row)
    return rows


class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        width = 15+24+len(KINDS)+2*len(LINKS)+32
        self.net = nn.Sequential(nn.Linear(width,96),nn.GELU(),nn.Dropout(.15),
                                 nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def eligible(text,question,pairs):
    """Exclude sentence spillover and incompatible relations before deciding."""
    tokens = words(text)
    allowed = []
    for a,b in pairs:
        if b>=len(tokens):
            allowed.append(False)
            continue
        bounds = (tokens[a].start(),tokens[b].end())
        candidate = text[slice(*bounds)]
        # Preserve abbreviations like U.S. and proper names like St. Louis.
        crosses = re.search(r"(?:[!?]|\b\w{3,}\.)\s+[A-Z]",candidate)
        allowed.append(not crosses and any(c.isalnum() for c in candidate)
                       and supports_relation(question,text,bounds))
    return allowed


def adjust_batch(trace,ranker,scale,examples,pairs):
    scores,check,related = trace[-1]
    rows = [(text,q,ix) for (text,q),ix in zip(examples,pairs.tolist(),strict=True)]
    delta = ranker(scores.new_tensor([describe(*row) for row in rows]))
    allowed = torch.tensor([eligible(*row) for row in rows],device=scores.device)
    allowed &= scores.gt(-1000)
    return trace[:-1]+[((scores+scale*delta).masked_fill(~allowed,-1e4),
                        check.masked_fill(~allowed,-1e4),related)]


def adjust(trace, ranker, scale, text, question, pairs):
    return adjust_batch(trace,ranker,scale,[(text,question)],pairs)
