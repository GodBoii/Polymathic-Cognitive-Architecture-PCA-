"""Review inferred graph operations and competing document claims before rendering."""
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from data_pipeline.typed_facts import key
from model_core.claim_encoder import FIELDS,Language
from model_core.discovery import Discovery
from model_core.corroboration import guard
from model_core.native_paths import Plan
from model_core.proof_workspace import ProofWorkspace,evidence,graph_candidate,question_state,score
from model_core.query_synthesis import expand


def adjudicate(options,scores,threshold):
    """Keep the source attached to each answer. A close incompatible rival blocks revision."""
    order = sorted(range(len(scores)),key=lambda i:-scores[i])
    if not order or scores[order[0]]<threshold:
        return dict(answer=None,reason="insufficient support")
    i = order[0]
    if len(order)>1 and scores[order[1]]>.8*scores[i]:
        return dict(answer=None,reason="competing passage candidates")
    row = options[i]
    return dict(answer=row["answer"],reason="workspace passage selection",
                confidence=scores[i],evidence=row["evidence"])


def review_steps(model,steps):
    reviews = []
    for depth,step in enumerate(steps,1):
        name,field,value = step["subject"],step["relation"],step["value"]
        if depth>1 and steps[depth-2]["value"]!=name:
            return None
        records = [(name,value,r["clause"],r["source"]) for r in step["evidence"]]
        if not records or not all(value in proof for _,_,proof,_ in records):
            return None
        option = graph_candidate(name,field,value,records,depth,1.)
        state = [float(k==field) for k in FIELDS]+[depth/4,1.]
        confidence = score(model,state,[option])[0]
        if confidence<.5:
            return None
        reviews.append(dict(step,workspace_score=confidence))
    return reviews


def inferred(facts,intent,q):
    subject,field = intent["subject"],intent["field"]
    if field=="unknown" or not subject or intent["confidence"]<.45:
        return None
    if " "+subject+" " not in " "+key(q)+" ":
        return None
    result = facts.execute(Plan(subject,(field,)))
    if result["reason"]=="missing link":
        return None
    return dict(result,operation=field,role_score=intent["confidence"])


def candidates(model,language,facts,q,base,trace,intent):
    if base["reason"] in ("unsupported time or negation","cycle","competing claims","missing link"):
        return dict(locked=base)
    if base.get("steps") and isinstance(base["steps"],list):
        checked = review_steps(model,base["steps"])
        if not checked:
            return dict(locked=dict(answer=None,reason="unverified intermediate step"))
        return dict(locked=dict(base,steps=checked))
    typed = inferred(facts,intent,q)
    if typed and typed["answer"]:
        checked = review_steps(model,typed["steps"])
        typed = dict(typed,steps=checked) if checked else None
    opts = evidence(trace,intent,language)
    scores = score(model,question_state(intent,0),opts)
    return dict(base=base,typed=typed,options=opts,scores=scores)


def decide(bundle,threshold,role_threshold):
    if "locked" in bundle:
        return bundle["locked"]
    base,typed,opts = bundle["base"],bundle["typed"],bundle["options"]
    suggestion = adjudicate(opts,bundle["scores"],threshold)
    if typed and typed["role_score"]>=role_threshold:
        if not typed["answer"]:
            return typed
        if suggestion["answer"] and key(suggestion["answer"])!=key(typed["answer"]):
            return dict(answer=None,reason="graph and passage disagree")
        if base["answer"] and key(base["answer"])!=key(typed["answer"]):
            return dict(answer=None,reason="graph and original answer disagree")
        witnesses = [e for r in opts if key(r["answer"])==key(typed["answer"]) for e in r["evidence"]]
        return dict(typed,passage_witnesses=witnesses[:3])
    if base["answer"]:
        matched = [r for r in opts if normalize(r["answer"])==normalize(base["answer"])]
        if not matched:
            return dict(answer=None,reason="no aligned affirmative clause")
        if suggestion["answer"] and key(suggestion["answer"])!=key(base["answer"]):
            return dict(answer=None,reason="workspace and original answer disagree")
        return dict(base,evidence=matched[0]["evidence"])
    return suggestion


class Verified:
    def __init__(self,root=Path("train/runs")):
        folder = root/"native"
        self.language = Language(folder)
        self.model = ProofWorkspace().eval()
        self.model.load_state_dict(torch.load(folder/"proof.pt",map_location="cpu",weights_only=True))
        self.agent = Discovery(root)

    def close(self):
        self.agent.close()

    def answer(self,q,settings,strict=False):
        from scripts.web_parent import trace_question
        if not q.strip() or len(q)>400:
            raise ValueError("Expected a short question")
        base,trace = trace_question(self.agent,q)
        intent = self.language.interpret(q)
        revised,clauses = expand(self.agent,q,trace,intent)
        bundle = candidates(self.model,self.language,self.agent.facts,q,base,revised,intent)
        result = decide(bundle,**settings)
        if strict:
            result = guard(result,base,revised,intent)
        return dict(result,generated_queries=clauses)
