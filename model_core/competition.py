"""Rerank evidence from both indexes with clause-level role checks."""
from collections import defaultdict
import re

import torch

from data_pipeline.evidence import normalize
from model_core.clause_roles import roles
from model_core.evidence_rank import choose_scored
from model_core.hypotheses import features
from model_core.library import terms
from model_core.predicate import classify
from model_core.reasoning import supports_relation


def analyze(question,items,models):
    query = normalize(question)
    requested = {}
    articles = {}
    sources = defaultdict(set)
    for row in items:
        doc = row["doc"]
        if row["allowed"]:
            sources[normalize(row["answer"])].add(doc["source"].partition("://")[2].partition("/")[0])
        title = re.sub(r" \([^()]+\)$","",doc["title"]).casefold()
        if title in requested:
            continue
        kind = None
        if len(title)>=3 and title in query:
            masked = query.replace(title,"entity")
            p = classify([masked],models["predicate"])[0]
            if p.max()>=.6:
                kind = models["predicate"]["labels"][int(p.argmax())]
        requested[title] = kind
    extras = []
    checked = []
    for row in items:
        doc = row["doc"]
        title = re.sub(r" \([^()]+\)$","",doc["title"]).casefold()
        kind = requested[title]
        text = doc["context"]
        span = tuple(row["bounds"])
        if kind and kind in models["clauses"]["labels"] and kind!="unknown" and text not in articles:
            articles[text] = {bounds:k for k,bounds,_ in roles(text,models["clauses"])}
        observed = articles.get(text,{}).get(span)
        conflict = bool(observed and kind and kind!="unknown" and observed!=kind)
        allowed = row["allowed"] and not conflict and supports_relation(question,text,span)
        checked.append(dict(row,allowed=allowed))
        name = normalize(row["answer"])
        extras.append([float(doc["source"].startswith("https://en.")),int(len(sources[name])>1),
                       int(title in query),int(bool(kind and kind==observed)),int(conflict),
                       len(set(terms(query))&set(terms(title)))/max(1,len(terms(query)))])
    return torch.cat((features(question,items),torch.tensor(extras)),1),checked


def judge(question,items,models):
    if not items:
        return choose_scored(question,[],[],1.)
    x,checked = analyze(question,items,models)
    scores = (x@models["coef"]+models["bias"]).sigmoid().tolist()
    return choose_scored(question,checked,scores,models["threshold"])
