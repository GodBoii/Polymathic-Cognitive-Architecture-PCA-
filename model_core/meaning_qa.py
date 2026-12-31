"""Use shared semantic representations for passage reranking and answer verification."""
from collections import defaultdict

import torch

from data_pipeline.evidence import normalize
from data_pipeline.meaning_pairs import encode
from model_core.corroboration import origin
from model_core.library import terms
from model_core.proof_workspace import clause,negative
from model_core.semantic_loop import Meaning


def restore(folder,device):
    state = torch.load(folder/"meaning.pt",map_location="cpu",weights_only=True)
    model = Meaning()
    model.load_state_dict(state["weights"])
    return model.to(device).eval()


@torch.inference_mode()
def inspect(model,q,trace,reset=False):
    pairs,refs = [],[]
    anchors = set(trace["anchors"])
    for r in trace["spans"]:
        doc = trace["docs"][r["document"]]
        a,b = r["bounds"]
        value = r["answer"]
        if not 0<=a<b<=len(doc["context"]) or doc["context"][a:b]!=value:
            raise ValueError("Unaligned answer")
        sentence = clause(doc["context"],a,b)
        if len(sentence.split())<4 or negative(sentence) or value not in sentence:
            continue
        overlap = anchors.intersection(terms(sentence+" "+doc["title"]))
        if not overlap:
            continue
        try:
            pairs.append(encode(q,sentence,value))
        except ValueError:
            continue
        refs.append((r,doc,sentence,len(overlap)/max(1,len(anchors))))
    if not refs:
        return []
    x = torch.tensor(pairs,device=next(model.parameters()).device)
    rank,classes = model(x,reset=reset)
    outputs = torch.stack([rank.sigmoid(),classes.softmax(1)[:,0],classes.softmax(1)[:,2]],1).tolist()
    groups = defaultdict(list)
    for (r,doc,text,coverage),(retrieval,support,contradiction) in zip(refs,outputs,strict=True):
        if contradiction>=.5:
            continue
        # Keep support and reader confidence attached to the same evidence occurrence.
        score = (.25*retrieval+.35*support+.25*r["features"][0]+.15*coverage)
        groups[normalize(r["answer"])].append(dict(answer=r["answer"],source=doc["source"],
                clause=text,score=score,retrieval=retrieval,support=support,contradiction=contradiction))
    options = []
    for group in groups.values():
        ordered = sorted(group,key=lambda x:-x["score"])
        best = ordered[0]
        second = next((r for r in ordered if origin(r["source"])!=origin(best["source"])
                       and normalize(r["clause"])!=normalize(best["clause"])),None)
        options.append(dict(best,score=best["score"]+.08*(second["score"] if second else 0.),
                            corroboration=second))
    return sorted(options,key=lambda x:-x["score"])


def select(parent,options,threshold,margin,minimum):
    # Preserve verified graph decisions, explicit conflicts and unsupported queries.
    if parent.get("steps") or parent.get("operation") or parent.get("program"):
        return parent
    if parent["reason"] not in {"insufficient support","historical passage estimate",
            "workspace passage selection","no eligible span"}:
        return parent
    if parent["answer"]:
        old = next((r for r in options if normalize(r["answer"])==normalize(parent["answer"])),None)
        if old and old["support"]>=minimum:
            return dict(parent,semantic_evidence=old)
        return dict(answer=None,reason="insufficient semantic support")
    if not options or options[0]["score"]<threshold:
        return parent
    if len(options)>1 and options[0]["score"]-options[1]["score"]<margin:
        return dict(answer=None,reason="ambiguous semantic evidence")
    return dict(options[0],reason="semantic evidence selection")
