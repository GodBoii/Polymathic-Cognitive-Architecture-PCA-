"""Adapt native evidence and compiled program steps to PCA's recurrent deliberation."""
from collections import defaultdict
import re

import torch
from torch import nn

from data_pipeline.evidence import normalize
from data_pipeline.typed_facts import key
from model_core.claim_encoder import FIELDS,padded,window
from model_core.library import terms
from model_core.native_votes import describe
from model_core.workspace import Deliberation

SIZE = 42
ROLES = {"author":{"author","writer"},"director":{"director"},"singer":{"artist","musicalArtist"},
         "performer":{"starring"},"birth":{"birthPlace"},"death":{"deathPlace"}}


def clause(text,a,b):
    left = max(text.rfind(mark,0,a) for mark in (". ","; ","! ","? ","\n"))
    right = min([pos for mark in (". ","; ","! ","? ","\n") if (pos:=text.find(mark,b))>=0]+[len(text)])
    return text[left+1:right].strip()


def negative(text):
    return bool(re.search(r"\b(?:never|not|incorrectly|falsely|denied|rumou?red|allegedly)\b",text,re.I))


def distinct(votes):
    """No repeated URL or copied clause can cast a second corroborating vote."""
    seen,used = set(),set()
    for row in sorted(votes,key=lambda r:-r["quality"]):
        fingerprint = normalize(row["clause"])
        if row["source"] in seen or fingerprint in used:
            continue
        seen.add(row["source"])
        used.add(fingerprint)
        yield row


def question_state(intent,depth):
    return intent["distribution"]+[min(depth,4)/4,int(bool(intent["subject"]))]


def evidence_state(rows):
    return [max(col) for col in zip(*(r["vector"] for r in rows))] if rows else [0.]*SIZE


class ProofWorkspace(nn.Module):
    def __init__(self):
        super().__init__()
        self.question = nn.Linear(len(FIELDS)+2,96)
        self.memory = nn.Linear(SIZE,128)
        self.project = nn.Linear(SIZE,266)
        self.workspace = Deliberation(SIZE)

    def forward(self,x,mask,q):
        memory = x.masked_fill(~mask[:,:,None],0.).amax(1)
        return self.workspace(self.project(x),mask,self.question(q),self.memory(memory),memory,rounds=3)


@torch.inference_mode()
def evidence(trace,intent,language):
    groups = defaultdict(list)
    items = []
    for row in trace["spans"]:
        d = trace["docs"][row["document"]]
        lo,hi = row["bounds"]
        if d["context"][lo:hi]!=row["answer"]:
            raise ValueError("Invalid source span")
        items.append(window(d["context"],lo,hi))
    if not items:
        return []
    probs = language.clauses(padded(items,"cpu"))[0].softmax(1)
    required = ROLES.get(trace["role"],set())
    if intent["field"]!="unknown" and intent["confidence"]>=.7:
        required = {intent["field"]}
    for r,p in zip(trace["spans"],probs,strict=True):
        d = trace["docs"][r["document"]]
        lo,hi = r["bounds"]
        text = clause(d["context"],lo,hi)
        if negative(text) or len(text.split())<4:
            continue
        title = key(d["title"])
        subject = intent["subject"]
        anchors = set(terms(subject)) or set(trace["anchors"])
        local = set(terms(text))|set(terms(title))
        match = len(anchors&local)/max(1,len(anchors))
        if not match:
            continue
        agreement = sum(float(p[FIELDS.index(k)]) for k in required)
        raw = describe(trace,r)
        vector = raw+[match,agreement,float(p[0]),float(p.max()),float(title==subject),
                      float(d.get("operation")=="synthesis"),float(len(text)>40)]
        groups[normalize(r["answer"])].append(dict(answer=r["answer"],clause=text,source=d["source"],
              title=d["title"],quality=match+.4*agreement+.3*raw[0],signals=vector,
              span=[lo+d["start"],hi+d["start"]]))
    options = []
    for group in groups.values():
        votes = list(distinct(group))
        first = votes[0]
        others = votes[1:]
        vector = first["signals"]+[min(4,len(votes))/4,max([v["signals"][0] for v in others] or [0.]),
                 max([v["signals"][31] for v in others] or [0.]),0.,0.]
        if len(vector)!=SIZE:
            raise ValueError("Evidence feature mismatch")
        options.append(dict(answer=first["answer"],vector=vector,evidence=[
            {k:r[k] for k in ("source","clause","title","span")} for r in votes[:3]]))
    return options


def graph_candidate(name,field,value,records,depth,confidence):
    """Embed a bound intermediate operation in the same verifier as passage spans."""
    evidence = [dict(source=url,clause=proof,title=name) for _,_,proof,url in records]
    vector = [0.]*SIZE
    vector[0] = confidence
    vector[30] = float(all(value in r["clause"] for r in evidence))
    vector[31] = confidence
    vector[34] = float(bool(name))
    vector[37] = min(4,len(set(r["source"] for r in evidence)))/4
    vector[40:] = [1.,min(depth,4)/4]
    return dict(answer=value,field=field,vector=vector,evidence=evidence)


def tensors(samples,device):
    pad = nn.utils.rnn.pad_sequence
    x = pad([torch.tensor([r["vector"] for r in rows] or [[0.]*SIZE]) for _,rows in samples],batch_first=True)
    valid = torch.arange(x.size(1))[None,:]<torch.tensor([len(rows) for _,rows in samples])[:,None]
    return x.to(device),valid.to(device),torch.tensor([q for q,_ in samples],dtype=torch.float32,device=device)


@torch.inference_mode()
def score(model,state,rows):
    if not rows:
        return []
    rank,check,related = model(*tensors([(state,rows)],next(model.parameters()).device))[-1]
    return (rank.softmax(1)*check.sigmoid()*related.sigmoid()[:,None])[0].tolist()
