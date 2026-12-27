"""Discriminate predicates for the same entity before selecting a source value."""
import re
from urllib.parse import quote

import torch

from model_core.reasoning import Verdict


def role(kind):
    return {"musicalArtist":"artist","composer":"musicComposer"}.get(kind,kind)


def mentions(db,question):
    """Find complete title spans. Mask the matched entity before learning its role."""
    tokens = re.findall(r"\w+",question.casefold())
    if not 2<=len(tokens)<=32:
        return []
    spans = {}
    for i in range(len(tokens)):
        for j in range(i+1,min(i+12,len(tokens))+1):
            title = " ".join(tokens[i:j])
            if len(title)>=3 and not title.isnumeric():
                spans[title] = (i,j)
    if not spans:
        return []
    marks = ",".join("?" for _ in spans)
    hits = db.execute(f"SELECT DISTINCT key FROM facts WHERE key IN ({marks})",tuple(spans))
    # Keep maximal spans. A matching short word inside a longer entity is not another subject.
    used = set()
    groups = []
    for title in sorted((r[0] for r in hits),key=lambda t:(-len(t.split()),-len(t),t)):
        i,j = spans[title]
        if used.intersection(range(i,j)):
            continue
        used.update(range(i,j))
        masked = " ".join(tokens[:i]+["entity"]+tokens[j:])
        rows = db.execute("SELECT subject,kind,object FROM facts WHERE key=? LIMIT 201",(title,)).fetchall()
        if len(rows)<=200:
            groups.append((masked,rows))
    return groups


def cues(text):
    words = text.split()
    return set(words)|{a+" "+b for a,b in zip(words,words[1:])}


def encode(texts,vocab):
    x = torch.zeros(len(texts),len(vocab))
    for i,text in enumerate(texts):
        indices = [vocab[w] for w in cues(text) if w in vocab]
        x[i,indices] = 1
    return x


def classify(texts,model):
    x = encode(texts,model["vocab"])
    return (x@model["weights"].T+model["bias"]).softmax(1)


def resolve(rows,kind):
    values = {(s,b) for s,k,b in rows if role(k)==kind}
    if not values:
        return None
    if len(values)>1:
        return Verdict("predicate","DBpedia 2016-10","",None,1,"multiple subjects or objects")
    subject,obj = values.pop()
    predicate = next(k for s,k,b in rows if (s,b)==(subject,obj) and role(k)==kind)
    source = "https://dbpedia.org/resource/"+quote(subject.replace(" ","_"),safe="()")
    text = f"{subject} [{predicate}] {obj}"
    return Verdict("predicate",source,text,(len(text)-len(obj),len(text)),1,"DBpedia 2016-10 statement")


def lookup(db,question,model):
    groups = mentions(db,question)
    if not groups or re.search(r"\b(?:not|except|never|now|today|current|currently|latest)\b",question,re.I):
        return None
    probs = classify([q for q,_ in groups],model)
    candidates = []
    for (q,rows),p in zip(groups,probs):
        score,i = p.max(0)
        kind = model["labels"][i.item()]
        if any(w not in model["context"] for w in q.split()):
            continue
        if kind=="unknown" or score<model["threshold"]:
            continue
        verdict = resolve(rows,kind)
        if verdict is not None:
            candidates.append(verdict)
    if len(candidates)>1:
        return Verdict("predicate","DBpedia 2016-10","",None,1,"ambiguous subject")
    return candidates[0] if candidates else None
