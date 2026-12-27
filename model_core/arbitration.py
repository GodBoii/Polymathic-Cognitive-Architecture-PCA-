"""Choose between a draft, a supported alternative and abstention."""
from collections import defaultdict
import re
from urllib.parse import unquote

import torch

from data_pipeline.evidence import normalize
from model_core.diagnosis import Cause,reviewed
from model_core.library import terms
from model_core.reasoning import Verdict
from model_core.revision import EXTRA_SUPPORT,revise


def article_id(url):
    # DBpedia and Wikipedia can describe the very same underlying article.
    return normalize(unquote(url.rsplit("/",1)[-1]).replace("_"," "))


def corroboration(question,options,items):
    query = set(terms(question))
    docs = {}
    votes = defaultdict(set)
    for item in items:
        doc = item["doc"]
        text = normalize(doc["context"])
        docs.setdefault(text,article_id(doc["source"]))
        if item["allowed"]:
            votes[normalize(item["answer"])].add(docs[text])
    features = []
    for row in options:
        doc = row["doc"]
        anchor = article_id(doc["source"])
        answer = normalize(row["answer"])
        match = re.compile(r"(?<!\w)"+re.escape(answer)+r"(?!\w)")
        # Count a mention even if the reader proposed a different span in that article.
        witnesses = set()
        overlap = 0.
        for text,identity in docs.items():
            if identity==anchor or text==normalize(doc["context"]) or answer not in text:
                continue
            hit = match.search(text)
            if hit:
                window = text[max(0,hit.start()-100):hit.start()]+" "+text[hit.end():hit.end()+100]
                overlap = max(overlap,len(query.intersection(terms(window)))/max(1,len(query)))
                witnesses.add(identity)
        features.append([min(len(witnesses),3)/3,overlap,int(bool(witnesses)),
                         int(bool(witnesses & votes[answer])),int(answer==anchor),
                         int(bool(witnesses) and answer.isnumeric())])
    return torch.tensor(features,dtype=torch.float32)


def inputs(q,first,rows,x,items,revision):
    initial = normalize(first.render()["answer"] or "")
    logits = x@revision["coef"]+revision["bias"]
    scores = torch.cat((logits,logits.new_zeros(1))).softmax(0)
    old = torch.tensor([normalize(r["answer"])==initial for r in rows])
    rival = scores.topk(2).values
    margin = scores[:-1]-torch.where(scores[:-1]==rival[0],rival[1],rival[0])
    summary = torch.stack((scores[:-1],margin,old.float(),old.float()*(first.score or 0.),
                           scores[-1].expand(len(rows))),1)
    return torch.cat((x,summary,corroboration(q,rows,items)),1),old


def select(first,rows,x,features,old,head):
    # A replacement must appear in the second search. An unanswered prompt
    # can also recover an earlier candidate from the combined evidence.
    logits = features@head["coef"]+head["bias"]
    if first.bounds:
        logits = logits.masked_fill(~old & ~x[:,EXTRA_SUPPORT].bool(),-torch.inf)
    probs = torch.cat((logits,logits.new_zeros(1))).softmax(0)
    score,i = probs[:-1].max(0)
    i = int(i)
    if first.bounds and old.any():
        prior = float(probs[:-1][old].max())
        if prior>=head["keep"] and (old[i] or score-prior<head["margin"] or score<head["accept"]):
            return reviewed(first,first,Cause.SUPPORTED,"kept draft after comparing evidence")
    if score<head["accept"] or (len(rows)>1 and score-probs[:-1].topk(2).values[1]<.04):
        reason = Cause.AMBIGUOUS if len(rows)>1 and score-probs[:-1].topk(2).values[1]<.04 else Cause.MISSING
        refusal = Verdict("library","offline indexes","",None,len(rows),"no reliable winner",float(score))
        return reviewed(first,refusal,reason,"withheld after comparison")
    row = rows[i]
    doc = row["doc"]
    if doc["context"][slice(*row["bounds"])]!=row["answer"]:
        raise ValueError("Proposed answer does not match source")
    if old[i]:
        return reviewed(first,first,Cause.SUPPORTED,"confirmed draft")
    result = Verdict("library",doc["source"],doc["context"],row["bounds"],len(rows),
                     "selected after comparing evidence",float(score))
    return reviewed(first,result,Cause.REASONING if first.bounds else Cause.MISSING,
                    "replaced draft" if first.bounds else "recovered answer")


def arbitrate(q,first,rows,x,items,revision,head):
    if head.get("anchor")=="review":
        first = revise(first,rows,x,revision)
    if not rows or not x[:,EXTRA_SUPPORT].bool().any():
        return reviewed(first,first,Cause.SUPPORTED if first.bounds else Cause.MISSING,
                        "no new eligible evidence")
    features,old = inputs(q,first,rows,x,items,revision)
    return select(first,rows,x,features,old,head)
