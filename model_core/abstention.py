"""Rank answer groups against an explicit no-evidence outcome."""
from collections import defaultdict

import torch

from data_pipeline.evidence import normalize
from model_core.competition import analyze
from model_core.reasoning import Verdict


def candidates(question,items,models):
    if not items:
        return [],None
    x,checked = analyze(question,items,models)
    groups = defaultdict(list)
    query = normalize(question)
    for i,row in enumerate(checked):
        name = normalize(row["answer"])
        if row["allowed"] and name and name not in query:
            groups[name].append(i)
    if not groups:
        return [],None
    examples,representatives = [],[]
    raw = x@models["coef"]+models["bias"]
    for indices in groups.values():
        # Only one vote per URL even when several fragments overlap.
        sources = {}
        for i in indices:
            src = items[i]["doc"]["source"]
            if src not in sources or raw[i]>raw[sources[src]]:
                sources[src] = i
        best = sorted(sources.values(),key=lambda j:-float(raw[j]))
        i = best[0]
        representatives.append(items[i])
        extra = [min(len(best),4)/4,float(raw[i].sigmoid()),
                 float(raw[best[1]].sigmoid()) if len(best)>1 else 0.,
                 int(any(items[j]["doc"].get("linked",False) for j in best)),
                 int(any("dbpedia.org/resource/" in source for source in sources)),
                 int(any(items[j]["doc"].get("mention") for j in best)),
                 min(len(groups),30)/30]
        examples.append(torch.cat((x[i],x.new_tensor(extra))))
    return representatives,torch.stack(examples)


def decide(rows,x,model):
    if not rows:
        return Verdict("library","offline indexes","",None,0,"no eligible evidence")
    logits = x@model["coef"]+model["bias"]
    # The null alternative has a fixed zero logit. Scores compete within the question.
    probs = torch.cat((logits,logits.new_zeros(1))).softmax(0)
    value,index = probs[:-1].max(0)
    if value<model["threshold"] or (len(rows)>1 and value-probs[:-1].topk(2).values[1]<.03):
        return Verdict("library","offline indexes","",None,len(rows),"insufficient or competing evidence",float(value))
    row = rows[int(index)]
    doc = row["doc"]
    return Verdict("library",doc["source"],doc["context"],row["bounds"],len(rows),
                   "selected against no evidence",float(value))
