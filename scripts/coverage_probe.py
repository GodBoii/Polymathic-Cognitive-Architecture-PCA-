"""Search for missing evidence by dropping individual modifiers, without gold terms."""
from collections import Counter
import json
from pathlib import Path
from urllib.parse import quote

import torch

from data_pipeline.evidence import normalize
from model_core.contrast import stem
from model_core.evidence_loop import pick
from model_core.inference import Session
from model_core.library import terms
from model_core.recheck import VERBS
from model_core.researcher import read,usable
from scripts.paired_reader import Paired,eligible


def additional(search,archive,q,seen):
    query = terms(q)[:12]
    keys = [w for w in query if w not in VERBS]
    if len(keys)<3:
        return []
    wanted = set(map(stem,query))
    results = {}
    for i in range(1,min(7,len(keys)-1)):
        expr = " AND ".join(f'"{t}"' for t in keys[:i]+keys[i+1:])
        for idx, in search.execute("SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 8",(expr,)):
            title,text = archive.execute("SELECT title,value FROM entries WHERE rowid=?",(idx,)).fetchone()
            source = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
            if source in seen or source in results:
                continue
            overlap = wanted.intersection(map(stem,terms(title+" "+text)))
            score = len(overlap)/len(wanted)
            results[source] = dict(source=source,context=text,title=title,coverage=score,
                                   recheck=True,rank=score)
    return sorted(usable(q,list(results.values())),key=lambda d:-d["rank"])[:5]


def run(root):
    torch.set_num_threads(2)
    folder = root/"private"
    expert = Paired(root,"cuda")
    cached = torch.load(folder/"arbitration2.pt",weights_only=True)
    rows = json.loads((folder/"expert2.json").read_text(encoding="utf8"))
    old = {q:r for q,_,r in map(json.loads,(folder/"baseline-mkqa.jsonl").read_text().splitlines())}
    counts = Counter()
    with Session(folder/"natural.pt",device="cuda",library=root/"library") as session:
        for (q,a,_,_,_,items),(question,truth,audit,entries) in zip(cached,rows,strict=True):
            if (q,a)!=(question,truth):
                raise ValueError("Mismatched cache")
            counts[tuple(audit).__str__()] += 1
            if audit[-1]:
                answer = old[q]["answer"]
                counts["available_abstain" if answer is None else
                       "available_exact" if answer==a else "available_nonmatch"] += 1
            docs = additional(session.search,session.archive.articles,q,{r["doc"]["source"] for r in items})
            counts["new_docs"] += len(docs)
            counts["new_coverage"] += not audit[0] and any(normalize(a) in normalize(d["context"]) for d in docs)
            pairs = [(q,d) for d in docs]
            extra = []
            if pairs:
                groups = read(session,pairs,depth=5)
                allowed = {normalize(r["answer"]) for r in items+sum(groups,[]) if r["allowed"]}
                for group in expert.expert.read(pairs):
                    for r in group:
                        r["features"].append(int(normalize(r["answer"]) in allowed))
                        extra.append(r)
            for key,options in (("original",entries),("expanded",entries+extra)):
                pred = old[q]["answer"]
                if eligible(old[q]):
                    candidate = pick(options,expert.net,expert.state["passes"],expert.state["threshold"])
                    pred = candidate and candidate["answer"]
                counts[key+"_attempts"] += pred is not None
                counts[key+"_exact"] += pred==a
    print(json.dumps(counts))


if __name__=="__main__":
    run(Path("train/runs"))
