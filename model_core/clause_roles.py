"""Learn the role of a named span from its local clause, independent of the entity name."""
import re

from model_core.predicate import classify

PERSON = re.compile(r"\b[A-Z][\w'’-]+(?: (?:[A-Z][\w'’-]+|[A-Z]\.|de|van)){1,4}\b")
NEGATIVE = re.compile(r"\b(?:not|never|neither|rumoured|allegedly|instead|uncredited)\b",re.I)


def contexts(text):
    for hit in PERSON.finditer(text):
        left = re.split(r"[.;!?\n]",text[:hit.start()])[-1]
        before = re.findall(r"[a-z]+",left.casefold())[-7:]
        if not before or NEGATIVE.search(left):
            continue
        after = re.findall(r"[a-z]+",text[hit.end():hit.end()+35].casefold())[:2]
        yield hit.span()," ".join(before+["entity"]+after)


def roles(text,model):
    items = list(contexts(text))
    if not items:
        return []
    probs = classify([q for _,q in items],model)
    results = []
    for (span,_),p in zip(items,probs):
        score,i = p.max(0)
        kind = model["labels"][int(i)]
        if kind!="unknown" and score>=model["threshold"]:
            results.append((kind,span,float(score)))
    return results
