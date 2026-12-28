"""Induce verbalizations for graph predicates from article clauses on disjoint titles."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re

import torch

from data_pipeline.place_memory import held
from data_pipeline.typed_facts import KINDS,key
from model_core.library import open_index


def observations(articles,graph,limit=160000):
    sql = "SELECT title,passage FROM docs WHERE lead=1 ORDER BY id LIMIT ?"
    for title,passage in articles.execute(sql,(limit,)):
        if not passage.startswith(title+" "):
            continue
        lead = passage[len(title):450]
        rows = graph.execute("SELECT kind,object FROM edges WHERE subject=? COLLATE NOCASE AND subject=? LIMIT 97",
                             (title,title)).fetchall()
        if len(rows)>96:
            continue
        objects = defaultdict(set)
        for kind,obj in rows:
            objects[obj].add(kind)
        for obj,kinds in objects.items():
            if len(kinds)!=1 or len(obj)<4:
                continue
            start = lead.find(" "+obj)
            if start<0 or (lead[start+1+len(obj):start+2+len(obj)] or " ").isalnum():
                continue
            prefix = re.split(r"[.;,!?()]",lead[:start])[-1].strip()
            words = []
            for token in reversed(prefix.split()[-6:]):
                if not token.isalpha() or not token.islower():
                    break
                words.append(token)
            if {"not","never","no","former"}&set(words):
                continue
            for n in range(2,len(words)+1):
                yield title," ".join(reversed(words[:n])),next(iter(kinds))


def fit(rows):
    counts = defaultdict(set)
    for title,phrase,kind in rows:
        if not held(key(title)):
            counts[phrase].add((title,kind))
    learned = {}
    for phrase,examples in counts.items():
        kind,n = Counter(k for _,k in sorted(examples)).most_common(1)[0]
        if n>=8 and n/len(examples)>=.9:
            learned[phrase] = (kind,n,len(examples))
    return learned


def run(root):
    folder = root/"library"
    articles = open_index(folder/"english.sqlite")
    graph = open_index(folder/"open_relations.sqlite")
    try:
        rows = list(observations(articles,graph))
    finally:
        articles.close()
        graph.close()
    learned = fit(rows)
    test = [(t,p,k) for t,p,k in rows if held(key(t))]
    matches = [(k,learned[p][0]) for t,p,k in test if p in learned]
    print(json.dumps(dict(train=len(rows)-len(test),held=len(test),phrases=len(learned),
                          kinds=len({v[0] for v in learned.values()}),matched=len(matches),
                          correct=sum(a==b for a,b in matches),
                          new=sorted({v[0] for v in learned.values()}-KINDS))))
    print(sorted(learned.items(),key=lambda r:-r[1][1])[:15])
    torch.save(learned,root/"private/phrases.pt")


if __name__=="__main__":
    run(Path("train/runs"))
