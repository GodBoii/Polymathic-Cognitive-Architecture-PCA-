"""Bounded graph exploration for program ranking, never for unique endpoint claims."""
from collections import defaultdict
from functools import lru_cache

from data_pipeline.natural_programs import tokens
from model_core.contrast import stem
from model_core.free_program import mentions, pieces, vector
from model_core.library import STOP


class Search:
    def __init__(self,db):
        self.db = db
        self.lookup = lru_cache(maxsize=4096)(self._lookup)

    def _lookup(self,name):
        edges = defaultdict(set)
        for start,end,prefix in (("subject","object",""),("object","subject","^")):
            sql = f"SELECT {start},kind,{end} FROM edges WHERE {start}=? COLLATE NOCASE LIMIT 513"
            for title,k,dest in self.db.execute(sql,(name,)):
                if title != dest:
                    edges[title,prefix+k].add(dest)
        return edges

    def anchors(self,q):
        for name,words in mentions(self.db,q):
            yield name,words
            prefix = name+" ("
            variants = self.db.execute(
                "SELECT DISTINCT subject COLLATE NOCASE FROM edges WHERE subject >= ? COLLATE NOCASE "
                "AND subject < ? COLLATE NOCASE LIMIT 4",(prefix,name+" )")).fetchall()
            for title, in variants:
                if title.endswith(")"):
                    yield title,words

    def paths(self,q):
        paths = {}
        for name,words in self.anchors(q):
            focus = {stem(w) for w in words if w not in STOP and w!="entity"}
            edges = self.lookup(name)
            budget = 16
            def priority(key):
                return (-int(bool(focus.intersection(pieces(key[1])))),len(edges[key]),key)
            for title,k in sorted(edges,key=priority):
                paths[title,(k,)] = words
                links = edges[title,k]
                if len(links)>budget:
                    continue
                budget -= len(links)
                for mid in sorted(links):
                    for (actual,r),ends in self.lookup(mid).items():
                        if mid==actual and ends-{title}:
                            paths[title,(k,r)] = words
        return paths


def features(words,path,lexicon):
    row = vector(words,path,lexicon)
    focus = [stem(w) for w in words if w not in STOP and w!="entity"]
    evidence = []
    for k in path:
        names = set(pieces(k))
        hits = [i for i,w in enumerate(focus) if w in names]
        evidence.append(max(hits,default=-1))
    row += [int(min(evidence)>=0), int(len(path)==2 and evidence[0]>evidence[1]>=0),
            int(len(path)==2 and evidence[0]==evidence[1]),
            int(len(path)==2 and path[0].startswith("^") and path[1].startswith("^")),
            min(words.count("of"),3)/3, int("and" in words)]
    return row
