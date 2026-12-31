"""Freeze thresholds before reading held-out answers. Audit the same questions on both routes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.native_reader import literal
from model_core.corroboration import guard
from model_core.verified_discovery import Verified,candidates,decide


def cases(agent,folder,part):
    if part in ("check","blind","final"):
        labels = json.loads((folder/f"web-{part}.json").read_text(encoding="utf8"))
    else:
        labels = list(map(json.loads,(folder/f"{part}.jsonl").read_text(encoding="utf8").splitlines()))
    with (folder/f"synthesis-{part}.jsonl").open(encoding="utf8") as f:
        for line,(question,truth,_) in zip(f,labels,strict=True):
            q,base,trace,intent,clauses = json.loads(line)
            if q!=question:
                raise ValueError("Question cache mismatch")
            bundle = candidates(agent.model,agent.language,agent.agent.facts,q,base,trace,intent)
            before = after = False
            for d in trace["docs"]:
                if any(literal(d["context"],a) for a in truth):
                    after = True
                    if d.get("operation")!="synthesis":
                        before = True
            yield q,truth,base,bundle,bool(clauses),before,after,trace,intent


def evaluate(rows,settings,strict=False):
    c = Counter()
    for q,truth,base,bundle,generated,before,after,trace,intent in rows:
        result = decide(bundle,**settings)
        if strict:
            result = guard(result,base,trace,intent)
        old,new = base["answer"],result["answer"]
        c["n"] += 1
        c["generated"] += generated
        c["retrieved"] += before
        c["added"] += after and not before
        c["original"] += old in truth
        c["original_attempts"] += old is not None
        c["exact"] += new in truth
        c["attempts"] += new is not None
        c["gained"] += new in truth and old not in truth
        c["lost"] += new not in truth and old in truth
        c["inferred"] += bool(result.get("operation") and new)
        c["inferred_exact"] += bool(result.get("operation") and new in truth)
        c["two_urls"] += len({e["source"] for e in result.get("evidence",[])})>=2
        c["conflict"] += "disagree" in result["reason"] or "competing" in result["reason"]
    return c


def fit(agent,folder):
    rows = [row for part in ("check","dev") for row in cases(agent,folder,part)]
    def quality(settings):
        c = evaluate(rows,settings)
        return 5*c["exact"]-c["attempts"]-3*c["lost"],c["exact"],-c["attempts"]
    settings = max([dict(threshold=t/100,role_threshold=k/100)
                    for t in (3,6,10,15,20,30,40,50,65,80,95) for k in (45,60,70,80,90,95)],
                   key=quality)
    (folder/"proof-settings.json").write_text(json.dumps(settings),encoding="utf8")
    print("development",settings,json.dumps(evaluate(rows,settings)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit",action="store_true")
    group.add_argument("--audit",action="store_true")
    group.add_argument("--question")
    parser.add_argument("--strict",action="store_true")
    parser.add_argument("--final",action="store_true",help="Audit the reserved second WebQuestions split")
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = Path("train/runs/native")
    agent = Verified()
    try:
        if args.fit:
            fit(agent,folder)
        else:
            settings = json.loads((folder/"proof-settings.json").read_text())
            if args.audit:
                for part in (("final",) if args.final else ("blind","test","transfer")):
                    rows = list(cases(agent,folder,part))
                    print(part,json.dumps(evaluate(rows,settings)),flush=True)
                    print(part,"strict",json.dumps(evaluate(rows,settings,True)),flush=True)
            else:
                print(json.dumps(agent.answer(args.question,settings,args.strict),indent=2))
    finally:
        agent.close()
