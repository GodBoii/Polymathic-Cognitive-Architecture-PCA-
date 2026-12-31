"""Trace native retrieval, span selection and verification without external reader weights."""
from pathlib import Path
import re

import torch

from data_pipeline.evidence import normalize
from model_core.article_search import Sections,interpret
from model_core.library import open_index
from model_core.native_search import Retriever,kind
from model_core.reader import Reader,batch,features,words
from model_core.researcher import compatible
from model_core.reasoning import conflict


def literal(text,answer):
    return re.search(r"(?<!\w)"+re.escape(normalize(answer))+r"(?!\w)",normalize(text)) is not None


def verified(q,doc,start,end):
    value = doc["context"][start:end]
    return (bool(re.search(r"\w",value)) and compatible(q,value) and not literal(q,value)
            and not conflict(q,doc["context"]) and value[-1] not in ",;:(")


def short_list(logits):
    left,right = logits.softmax(-1).unbind(1)
    mass = left[:,:,None]*torch.nn.functional.pad(right,(0,13)).unfold(1,14,1)
    scores,indices = mass.flatten(1).topk(6)
    return scores.tolist(),indices.tolist()


class Native:
    def __init__(self,root=Path("train/runs"),device="cpu"):
        self.device = device
        net = Retriever().eval()
        net.load_state_dict(torch.load(root/"native/retriever.pt",map_location="cpu",weights_only=True))
        self.reader = Reader().eval()
        self.reader.load_state_dict(torch.load(root/"recovery/span_policy.pt",map_location="cpu",weights_only=True))
        self.reader.to(device)
        self.db = open_index(root/"library/articles.sqlite")
        self.sections = Sections(self.db,net)

    def close(self):
        self.db.close()

    @torch.inference_mode()
    def trace(self,q):
        if not q.strip() or len(q)>400 or len(words(q))>40:
            raise ValueError("Expected a short, non-empty question")
        goal = interpret(q)
        hits = self.sections.search(goal)
        docs,intent = self.sections.rank(q,goal,hits)
        docs = [d for d in docs if 0<len(words(d["context"]))<=512]
        # Read both rankings for paired evaluation, without access to labels.
        lexical = sorted(range(len(docs)),key=lambda i:-docs[i]["lex"])[:8]
        selected = list(dict.fromkeys(list(range(min(8,len(docs))))+lexical))
        trace = dict(role=goal.role,anchors=goal.anchors,cues=goal.cues,articles=len(hits),
                     intent=intent,docs=[],spans=[])
        batch_docs = [dict(docs[i],lexical=i in lexical,semantic_top=i<8) for i in selected]
        return self.read_documents(q,trace,batch_docs)

    @torch.inference_mode()
    def read_documents(self,q,trace,batch_docs):
        """Append one round of independently retrieved documents to a new trace."""
        if not batch_docs:
            return trace
        trace = dict(trace,docs=list(trace["docs"]),spans=list(trace["spans"]))
        intent = trace["intent"]
        inputs = [features(d["context"],q) for d in batch_docs]
        history = self.reader(*batch(inputs,self.device))
        scores,pairs = short_list(history[-1])
        earlier = short_list(history[0])[1]
        for j,d in enumerate(batch_docs):
            index = len(trace["docs"])
            trace["docs"].append(d)
            tokens = inputs[j][2]
            for s,p in zip(scores[j],pairs[j]):
                a,b = p//14,p//14+p%14
                if s<=0 or b>=len(tokens):
                    continue
                lo,hi = tokens[a].start(),tokens[b].end()
                value = d["context"][lo:hi]
                if not verified(q,d,lo,hi):
                    continue
                vector = [s,float(p==earlier[j][0]),d["coverage"],d["cue"],d["semantic"],
                          float(d["start"]==0),d["step"],intent[kind(value)],min(len(value),60)/60,
                          float(value.istitle()),float(value.isnumeric()),lo/len(d["context"])]
                trace["spans"].append(dict(answer=value,document=index,bounds=[lo,hi],features=vector))
        return trace


def choices(trace,mode="semantic_top"):
    sources = {}
    for row in trace["spans"]:
        doc = trace["docs"][row["document"]]
        if doc[mode]:
            name = normalize(row["answer"])
            votes = sources.setdefault(name,{})
            if doc["source"] not in votes or votes[doc["source"]]["features"][0]<row["features"][0]:
                votes[doc["source"]] = row
    for votes in sources.values():
        best = max(votes.values(),key=lambda r:r["features"][0])
        yield dict(best,vector=best["features"]+[min(4,len(votes))/4,
                   sum(r["features"][0] for r in votes.values())/len(votes)])
