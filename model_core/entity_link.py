"""Compare article openings without using the titles as evidence of identity."""
import re

import torch

from model_core.contrast import stem
from model_core.library import STOP


def signature(base,text):
    hidden = set(base.casefold().split())|STOP
    words = [w for w in re.findall(r"\w+",text[:550])
             if len(w)>1 and w.casefold() not in hidden]
    tokens = [stem(w.casefold()) for w in words]
    return (set(tokens),set(tokens[:12]),set(zip(tokens,tokens[1:])),
            {w.casefold() for w in words if w[0].isupper()},
            {w for w in words if w.isdigit() and len(w)==4})


def similarity(left,right):
    row = []
    for a,b in zip(left,right,strict=True):
        n = len(a&b)
        row.extend([n/max(1,len(a|b)),n/max(1,min(len(a),len(b))),
                    min(n,5)/5,int(n>0),int(bool(a and b) and not n)])
    return row


def link(base,text,options,model):
    if not options:
        return None
    anchor = signature(base,text)
    x = torch.tensor([similarity(anchor,signature(base,body)) for _,body in options])
    scores = (x@model["coef"]+model["bias"]).sigmoid()
    values,order = scores.sort(descending=True)
    if values[0]<model["minimum"] or (len(values)>1 and values[0]-values[1]<model["margin"]):
        return None
    return options[int(order[0])][0]
