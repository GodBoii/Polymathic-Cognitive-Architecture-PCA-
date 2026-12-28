"""Propose source-linked additions on unseen leads. Quarantine them outside the graph."""
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

import torch

from data_pipeline.relations import NAME
from model_core.library import open_index


def matcher(phrases):
    # Limit automatic extraction to affirmative attribution constructions.
    eligible = [p for p,(kind,n,total) in phrases.items() if n>=20 and n/total>=.93
                and p.endswith(" by") and kind in {"director","author","developer","artist","publisher"}]
    if not eligible:
        raise ValueError("No supported attribution phrases")
    return re.compile(r" ("+"|".join(map(re.escape,sorted(eligible,key=lambda p:-len(p))))+
                      rf") ({NAME})(?=[.,;]|$)")


def propose(title,text,phrases,pattern):
    if not text.startswith(title+" "):
        return
    first = re.split(r"(?<=[.!?])\s+",text,maxsplit=1)[0]
    if len(first)>400:
        return
    for hit in pattern.finditer(first,len(title)):
        prefix = first[len(title):hit.start()]
        subject_clause = re.sub(r"\([^()]*\)","",prefix).strip()
        if not re.match(r"^(?:is|was)\b",subject_clause) or re.search(
                r"[,;]|\b(?:known for|actor|appeared|portraying|starred|including|which|who|featuring)\b",subject_clause,re.I):
            continue
        if re.search(r"\b(not|never|unlike|except|rumored|allegedly|originally|based on|sequel to|remake of)\b",prefix,re.I):
            continue
        phrase,obj = hit.groups()
        if " and " in obj or len(obj)<4 or obj==title or obj.endswith((" of"," the"," and")):
            continue
        yield phrases[phrase][0],obj,phrase,first[:hit.end()]


def run(root):
    folder = root/"library"
    phrases = torch.load(root/"private/phrases.pt",weights_only=True)
    pattern = matcher(phrases)
    archive = open_index(folder/"english.sqlite")
    graph = open_index(folder/"open_relations.sqlite")
    tmp = folder/"induced.tmp"
    out = sqlite3.connect(tmp)
    counts = Counter()
    try:
        out.executescript("DROP TABLE IF EXISTS proposals; CREATE TABLE proposals(subject,kind,object,phrase,proof,url);")
        for title,text,url in archive.execute("SELECT title,passage,url FROM docs WHERE lead=1 ORDER BY id LIMIT -1 OFFSET 160000"):
            for kind,obj,phrase,proof in propose(title,text,phrases,pattern):
                if not archive.execute("SELECT 1 FROM docs WHERE title=? COLLATE NOCASE AND lead=1",(obj,)).fetchone():
                    continue
                known = {r[0] for r in graph.execute(
                    "SELECT object FROM edges WHERE subject=? COLLATE NOCASE AND subject=? AND kind=?",(title,title,kind))}
                if known:
                    counts["agrees" if obj in known else "different"] += 1
                else:
                    out.execute("INSERT INTO proposals VALUES(?,?,?,?,?,?)",(title,kind,obj,phrase,proof,url))
                    counts["new_"+kind] += 1
        out.execute("CREATE INDEX proposal_titles ON proposals(subject COLLATE NOCASE,kind)")
        out.commit()
        print(json.dumps(counts),flush=True)
    finally:
        out.close()
        graph.close()
        archive.close()
    tmp.replace(folder/"induced.sqlite")


if __name__=="__main__":
    run(Path("train/runs"))
