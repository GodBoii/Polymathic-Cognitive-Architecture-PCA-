"""Reserve a second subject-disjoint sample, excluding even the mined training titles."""
import json
from pathlib import Path
import random

import torch

from data_pipeline.web_holdout import read,key
from model_core.verified_discovery import Verified
from model_core.query_synthesis import expand
from scripts.web_parent import trace_question


def reserve(folder):
    used = set()
    seen = set()
    for part in ("fit","check","blind"):
        for q,_,subject in json.loads((folder/f"web-{part}.json").read_text(encoding="utf8")):
            used.add(subject)
            seen.add(key(q))
    for part in ("train","dev","transfer","test"):
        seen.update(key(json.loads(line)[0]) for line in
                    (folder/f"{part}.jsonl").read_text(encoding="utf8").splitlines())
    for line in (folder/"clauses.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row[0]==0:
            used.add(key(row[1]))
    pool = list(read(folder,"test"))
    random.Random(933).shuffle(pool)
    selected = []
    for q,answers,subject in pool:
        if subject in used or key(q) in seen:
            continue
        selected.append([q,answers,subject])
        used.add(subject)
        seen.add(key(q))
        if len(selected)==160:
            break
    if len(selected)!=160:
        raise ValueError("Insufficient new subjects")
    path = folder/"web-final.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=selected:
        raise ValueError("Frozen sample changed")
    path.write_text(json.dumps(selected),encoding="utf8")
    return selected


if __name__=="__main__":
    torch.set_num_threads(2)
    folder = Path("train/runs/native")
    rows = reserve(folder)
    print("reserved",len(rows),flush=True)
    agent = Verified()
    try:
        path = folder/"synthesis-final.jsonl"
        with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
            for i,(q,_,_) in enumerate(rows,1):
                parent,trace = trace_question(agent.agent,q)
                intent = agent.language.interpret(q)
                new,queries = expand(agent.agent,q,trace,intent)
                print(json.dumps([q,parent,new,intent,queries]),file=out)
                if i%40==0:
                    print(i,flush=True)
        path.with_suffix(".tmp").replace(path)
    finally:
        agent.close()
