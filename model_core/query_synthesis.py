"""Compose new retrieval clauses from predicted subject words and learned support terms."""
from model_core.library import terms
from model_core.rediscovery import merge


def synthesize(q,trace,intent):
    existing = set(terms(q))
    selected = terms(intent["subject"])
    if not selected:
        selected = sorted(trace["anchors"],key=lambda w:(-len(w),w))
    prefix = list(dict.fromkeys(selected))[:3]
    if not prefix:
        return []
    generated = []
    for term in intent["generated"]:
        if term.isalpha() and term not in existing:
            generated.append(prefix+[term])
    return generated[:2]


def expand(agent,q,trace,intent):
    clauses = synthesize(q,trace,intent)
    if not clauses:
        return trace,clauses
    extra = agent.engine.collect(agent.native,q,trace,"relax",clauses)
    for doc in extra["docs"]:
        doc["operation"] = "synthesis"
    return merge(trace,extra),clauses
