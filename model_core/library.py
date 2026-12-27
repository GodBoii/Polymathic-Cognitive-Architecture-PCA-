"""Retrieve encyclopedia evidence without sending questions or local data off-device."""
from collections import Counter
import math
import re
import sqlite3

from data_pipeline.evidence import normalize
from model_core.contrast import stem


STOP = set("""a an the of which where when how what are who whom whose why do did does
is was were have had has be been being or and for on in at to as it this that by with
from he she his her their they you i we out into about there can are any will many
much get got name called known first last most current also ever some all your""".split())


def terms(text):
    return list(dict.fromkeys(w for w in re.findall(r"\w+",normalize(text)) if w not in STOP and len(w)>1))


def open_index(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def retrieve(db,question,limit=6):
    query = terms(question)[:12]
    if not query or not 1<=limit<=16:
        return []
    # Seek full phrases and pairs of terms first, then allow one-word titles.
    keys = [f'"{word}"' for word in query]
    clauses = [" AND ".join(keys)]
    if len(keys)>2:
        clauses.append(" OR ".join(f"({a} AND {b})" for a,b in zip(keys,keys[1:])))
    if len(keys)>1:
        clauses.append("title : ("+" OR ".join(keys)+")")
    candidates = {}
    for clause in clauses:
        records = db.execute("""SELECT docs.id,docs.title,docs.passage,docs.url,docs.lead,hits.cost
                                FROM (SELECT rowid, rank AS cost FROM search WHERE search MATCH ?
                                      AND rank MATCH 'bm25(3.0,1.0)' ORDER BY rank LIMIT 24) hits
                                JOIN docs ON docs.id=hits.rowid""",(clause,))
        for idx,title,body,url,lead,cost in records:
            candidates[idx] = (title,body,url,lead,-cost)
        if len(candidates)>=24:
            break
    wanted = set(map(stem,query))
    texts = [(r,set(map(stem,terms(r[0]))),set(map(stem,terms(r[1])))) for r in candidates.values()]
    df = Counter(w for _,a,b in texts for w in wanted&(a|b))
    weights = {w:1+math.log((len(texts)+1)/(df[w]+1)) for w in wanted}
    ranked = []
    for (title,text,url,lead,bm),heading,body in texts:
        matched = wanted&(heading|body)
        if len(matched)<min(2,len(wanted)):
            continue
        coverage = sum(weights[w] for w in matched)/sum(weights.values())
        title_score = len(heading&wanted)/max(1,len(heading))
        score = coverage + .16*title_score + .045*lead + .003*min(bm,35)
        ranked.append(dict(title=title,context=text,source=url,coverage=coverage,rank=score))
    return sorted(ranked,key=lambda row:(-row["rank"],row["source"],row["context"]))[:limit]
