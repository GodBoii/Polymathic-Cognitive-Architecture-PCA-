"""One optional reconsideration using evidence absent from the original search."""
from collections import defaultdict

import torch

from data_pipeline.evidence import normalize
from model_core.abstention import candidates,decide
from model_core.diagnosis import Cause,reviewed
from model_core.library import terms


EXTRA_SUPPORT = -10  # third of twelve additional features


def reconsider(question,items,new,competition,abstain):
    before,x = candidates(question,items,competition)
    draft = decide(before,x,abstain)
    after,z = candidates(question,items+new,competition)
    if not after:
        return draft,[],None
    prior = {}
    if before:
        logits = x@abstain["coef"]+abstain["bias"]
        probs = torch.cat((logits,logits.new_zeros(1))).softmax(0)
        prior = {normalize(r["answer"]):float(p) for r,p in zip(before,probs[:-1])}
    support = defaultdict(dict)
    for row in new:
        if row["allowed"]:
            doc = row["doc"]
            name = normalize(row["answer"])
            support[name][doc["source"]] = max(support[name].get(doc["source"],0.),
                                                row["confidence"]*doc["coverage"])
    extra = []
    intent = normalize(question).split()[0]
    for r in after:
        name = normalize(r["answer"])
        votes = support.get(name,{})
        text = r["doc"]["context"]
        a,b = r["bounds"]
        local = set(terms(text[max(0,a-70):a]+" "+text[b:b+70]))
        query = set(terms(question))
        extra.append([prior.get(name,0.),float(name in prior),int(bool(votes)),
                      min(len(votes),3)/3,max(votes.values(),default=0.),
                      int(name in prior and bool(votes)),int(r["doc"].get("recheck",False)),
                      len(local&query)/max(1,len(query)),int(intent=="who"),int(intent=="when"),
                      int(intent=="where"),int(intent=="how")])
    return draft,after,torch.cat((z,z.new_tensor(extra)),1)


def revise(first,rows,x,weights):
    if not rows:
        return reviewed(first,first,Cause.MISSING,"no additional support")
    if not x[:,EXTRA_SUPPORT].bool().any():
        return reviewed(first,first,Cause.SUPPORTED if first.bounds else Cause.MISSING,
                        "no additional eligible evidence")
    final = decide(rows,x,weights)
    if first.bounds and final.bounds:
        if normalize(first.render()["answer"])==normalize(final.render()["answer"]):
            return reviewed(first,first,Cause.SUPPORTED,"retained after rechecking")
        # An alternative needs direct second-pass support to overturn a prior answer.
        idx = next(i for i,r in enumerate(rows) if r["doc"]["source"]==final.source and
                   r["doc"]["context"]==final.evidence and r["bounds"]==final.bounds)
        if not x[idx,EXTRA_SUPPORT]:
            return reviewed(first,first,Cause.AMBIGUOUS,"replacement unverified")
        return reviewed(first,final,Cause.REASONING,"re-ranked with additional evidence")
    if final.bounds:
        return reviewed(first,final,Cause.MISSING,"recovered after a second search")
    logits = x@weights["coef"]+weights["bias"]
    competing = len(rows)>1 and logits.topk(2).values.diff().abs().item()<.25
    cause = Cause.AMBIGUOUS if competing else Cause.MISSING
    return reviewed(first,final,cause,"withheld after rechecking")
