"""Retrieve full local articles, then rank bounded passages from any section."""
from dataclasses import dataclass
from functools import lru_cache
import re

import torch

from model_core.library import terms
from model_core.native_search import ids

# These are query alternatives, never answer values.
ROLES = (
    (r"\b(wrote|written|author|writer)\b","author","written writer novelist"),
    (r"\b(plays?|played|portrayed|voices?|voiced)\b","performer","portrayed actor cast starring"),
    (r"\b(sings?|sang|sung|recorded)\b","singer","recorded song singer performed"),
    (r"\b(directed|director)\b","director","directed filmmaker"),
    (r"\b(born|birth)\b","birth","born birthplace"),
    (r"\b(died|death)\b","death","died death"),
    (r"\b(release[ds]?|came out|come out|aired)\b","release","released premiered broadcast"),
    (r"\b(located|situated|where)\b","place","located situated"),
    (r"\b(won|winner)\b","winner","winner champions"),
)


@dataclass(frozen=True)
class Goal:
    role: str
    anchors: tuple
    cues: tuple


def interpret(q):
    for pattern,role,alt in ROLES:
        if re.search(pattern,q,re.I):
            words = terms(re.sub(pattern," ",q,flags=re.I))
            return Goal(role,tuple(words[:10]),tuple(alt.split()))
    return Goal("open",tuple(terms(q)[:10]),())


def queries(goal):
    anchors = sorted(goal.anchors,key=lambda w:-len(w))[:6]
    if not anchors:
        return []
    keys = [f'"{w}"' for w in anchors]
    result = [" AND ".join(keys)]
    if goal.cues:
        cue = " OR ".join(f'"{w}"' for w in goal.cues)
        result.append(" AND ".join(keys[:3]+["("+cue+")"]))
    elif len(keys)>3:
        result.append(" AND ".join(keys[:3]))
    return list(dict.fromkeys(result))


def windows(body):
    """Keep absolute character offsets into the stored full article."""
    for m in re.finditer(r"[^\n]+",body):
        if len(m.group())<20:
            continue
        start = m.start()
        while start<m.end():
            end = min(start+800,m.end())
            if end<m.end():
                split = body.rfind(" ",start+550,end)
                if split!=-1:
                    end = split
            yield start,body[start:end]
            if end==m.end():
                break
            start = end-100


class Sections:
    def __init__(self,db,net):
        self.db = db
        self.net = net
        self.article = lru_cache(maxsize=128)(self._article)

    def _article(self,i):
        return self.db.execute("SELECT title,body,url FROM docs WHERE id=?",(i,)).fetchone()

    def search(self,goal):
        hits = {}
        for step,expr in enumerate(queries(goal)):
            # Bound expansion before loading large article bodies.
            sql = "SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 7"
            for i, in self.db.execute(sql,(expr,)):
                hits.setdefault(i,step)
        return hits

    @torch.no_grad()
    def rank(self,q,goal,hits):
        anchors = set(goal.anchors)
        cues = set(goal.cues)
        pool = []
        for i,step in hits.items():
            title,body,url = self.article(i)
            heading = set(terms(title))
            matched = anchors & heading
            rows = []
            for pos,(start,text) in enumerate(windows(body)):
                low = text.lower()
                found = {w for w in anchors if w in low}
                if not found and not matched:
                    continue
                coverage = len(matched|found)/max(1,len(anchors))
                cue = int(any(w in low for w in cues))
                score = coverage+.24*cue+.15*len(found)/max(1,len(anchors))+.08*(pos==0)
                rows.append((score,start,text,coverage,cue))
            for score,start,text,coverage,cue in sorted(rows,key=lambda v:-v[0])[:6]:
                pool.append(dict(doc=i,source=url,title=title,start=start,context=text,
                                 step=step,lex=score,coverage=coverage,cue=cue))
        if not pool:
            return [],[]
        sims,intent = self.net([ids(q,True)],[ids(d["context"]) for d in pool])
        for d,s in zip(pool,sims[0].tolist(),strict=True):
            d["semantic"] = s/16
            d["rank"] = d["lex"]+.8*d["semantic"]
        return sorted(pool,key=lambda d:-d["rank"]),intent[0].softmax(0).tolist()
