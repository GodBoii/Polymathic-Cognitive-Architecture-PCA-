"""Generate new local evidence from a question and observed gaps in its first search."""
from urllib.parse import quote

import torch

from model_core.acquisition import Archive,phrases,unique_alias
from model_core.library import terms
from model_core.native_search import ids
from model_core.reader import words
from model_core.recheck import open_search,VERBS

ACTIONS = ("title","relax","pivot")


def alternatives(q,trace):
    anchors = [w for w in trace["anchors"] if w not in VERBS]
    counts = {w:sum(w in d["context"].casefold() for d in trace["docs"]) for w in anchors}
    ranked = sorted(anchors,key=lambda w:(-counts[w],-len(w)))
    # Try the best supported anchor group and then restore one missing modifier.
    variants = [ranked[:3],ranked[:2],anchors[-3:]]
    missing = [w for w in anchors if not counts[w]]
    if missing:
        variants.insert(0,ranked[:2]+missing[:1])
    names = []
    for row in sorted(trace["spans"],key=lambda r:-r["features"][0]):
        name = row["answer"]
        if name.istitle() and len(name)>3 and name not in names:
            names.append(name)
        if len(names)==2:
            break
    return dict(title=list(dict.fromkeys(phrases(q)))[:36],
                relax=list(dict.fromkeys(tuple(dict.fromkeys(v)) for v in variants if len(v)>=2)),
                pivot=names)


class Expansion:
    def __init__(self,folder):
        self.search = open_search(folder)
        self.archive = Archive(folder,None)

    def close(self):
        self.archive.close()
        self.search.close()

    def sources(self,action,values):
        if action=="relax":
            for group in values:
                expr = " AND ".join('"'+w+'"' for w in group)
                for idx, in self.search.execute(
                        "SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 6",(expr,)):
                    yield self.archive.articles.execute(
                        "SELECT title,value FROM entries WHERE rowid=?",(idx,)).fetchone()
        elif action in ("title","pivot"):
            for name in values:
                yield from self.archive.entries(name)
                alias = unique_alias(self.archive.aliases,name)
                if alias:
                    yield from self.archive.entries(alias)
        else:
            raise ValueError(action)

    @torch.inference_mode()
    def collect(self,reader,q,trace,action,values):
        seen = {d["context"] for d in trace["docs"]}
        anchors = set(trace["anchors"])
        docs = []
        for title,body in self.sources(action,values):
            if body in seen or not 1<=len(words(body))<=512:
                continue
            seen.add(body)
            overlap = anchors.intersection(terms(title+" "+body))
            if not overlap:
                continue
            url = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
            docs.append(dict(title=title,context=body,source=url,start=0,step=1,lexical=False,
                             semantic_top=True,cue=int(bool(set(trace["cues"])&set(terms(body)))),
                             coverage=len(overlap)/max(1,len(anchors)),operation=action))
        result = dict(trace,docs=[],spans=[])
        if not docs:
            return result
        sims,intent = reader.sections.net([ids(q,True)],[ids(d["context"]) for d in docs])
        result["intent"] = intent[0].softmax(0).tolist()
        for d,s in zip(docs,sims[0].tolist(),strict=True):
            d["semantic"] = s/16
        docs.sort(key=lambda d:-(d["coverage"]+.7*d["semantic"]+.1*d["cue"]))
        return reader.read_documents(q,result,docs[:5])


def merge(trace,extra):
    docs,spans = list(trace["docs"]),list(trace["spans"])
    seen = {d["context"] for d in docs}
    remap = {}
    for i,d in enumerate(extra["docs"]):
        if d["context"] not in seen:
            remap[i] = len(docs)
            docs.append(d)
            seen.add(d["context"])
    for s in extra["spans"]:
        if s["document"] in remap:
            spans.append(dict(s,document=remap[s["document"]]))
    return dict(trace,docs=docs,spans=spans)
