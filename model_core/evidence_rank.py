"""Estimate support for a proposed answer using retrieval, reader and cross-document signals."""
from collections import defaultdict
import re

import torch

from data_pipeline.evidence import normalize
from model_core.library import terms
from model_core.contrast import stem
from model_core.reasoning import Verdict


def evidence_features(question,proposals):
    query = set(map(stem,terms(question)))
    sources = defaultdict(set)
    for row in proposals:
        if row["allowed"]:
            sources[normalize(row["answer"])].add(row["doc"]["source"])
    examples = []
    for row in proposals:
        doc = row["doc"]
        name = normalize(row["answer"])
        passage = doc["context"]
        start,end = row["bounds"]
        title = set(map(stem,terms(doc["title"])))
        neighbors = set(map(stem,terms(passage[max(0,start-125):end+125])))
        ans = set(map(stem,terms(name)))
        def ratio(a,b):
            return len(a&b)/max(1,len(a))
        examples.append([row["confidence"],row["peak"],doc["coverage"],doc["rank"],
                         ratio(query,title),ratio(title,query),ratio(query,neighbors),
                         ratio(ans,title),ratio(ans,query),min(len(name),50)/50,
                         int(name in normalize(question)),int(name==normalize(doc["title"])),
                         min(len(sources[name])-1,3),int(start<140),int(start==0),
                         int(name.isnumeric()),int(row["answer"].istitle()),int("," in name),
                         int(" " in name),int(bool(re.search(r"\b\d{4}\b",name))),
                         int(question.lower().startswith("who ")),int(question.lower().startswith("when ")),
                         int(question.lower().startswith("how many ")),int(question.lower().startswith("where "))])
    return torch.tensor(examples,dtype=torch.float32)


def choose(question,proposals,weights,threshold):
    if not proposals:
        return Verdict("library","local index","",None,0,"no relevant documents")
    x = evidence_features(question,proposals)
    scores = ((x @ weights["coef"])+weights["bias"]).sigmoid().tolist()
    return choose_scored(question,proposals,scores,threshold)


def choose_scored(question,proposals,scores,threshold):
    candidates = {}
    for score,row in zip(scores,proposals,strict=True):
        key = normalize(row["answer"])
        if not row["allowed"] or key in normalize(question):
            continue
        if score>candidates.get(key,(-1,None))[0]:
            candidates[key] = score,row
    ranked = sorted(candidates.values(),key=lambda item:item[0],reverse=True)
    if not ranked or ranked[0][0]<threshold or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.05):
        return Verdict("library","local index","",None,len(proposals),"insufficient or conflicting support")
    score,row = ranked[0]
    doc = row["doc"]
    return Verdict("library",doc["source"],doc["context"],row["bounds"],len(proposals),
                   "candidate from 2023 encyclopedia",score)
