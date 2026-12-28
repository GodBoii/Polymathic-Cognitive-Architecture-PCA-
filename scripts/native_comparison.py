"""Optional reporting only. Compare recorded baseline decisions after native evaluation."""
from collections import Counter
import json
from pathlib import Path

from model_core.native_paths import Facts
from model_core.native_policy import route
from model_core.native_reader import literal
from model_core.native_votes import choose,restore
from train.native_policy import load


def compare(root):
    folder = root/"native"
    net,_ = restore(folder)
    threshold = json.loads((folder/"budget.json").read_text())["threshold"]
    path = root/"private/baseline-mkqa.jsonl"
    base = {q:(a,r["answer"]) for q,a,r in map(json.loads,path.read_text(encoding="utf8").splitlines())}
    facts = Facts(root)
    counts = Counter()
    try:
        for q,truth,trace in load(folder,"test"):
            result = route(q,facts) or choose(trace,net,threshold)
            original,old = base.pop(q)
            if truth!=original:
                raise ValueError("Reference mismatch")
            hit = result["answer"] in truth
            counts[("both" if hit else "lost") if old in truth else ("gained" if hit else "neither")] += 1
            if hit and result.get("article_span"):
                counts["after_2000"] += result["article_span"][0]>2000
            for label,step in (("union",None),("initial",0),("additional",1)):
                counts[label] += any(literal(d["context"],truth[0]) for d in trace["docs"]
                                     if step is None or d["step"]==step)
        if base:
            raise ValueError("Incomplete native test")
    finally:
        facts.close()
    return counts


if __name__=="__main__":
    print(json.dumps(compare(Path("train/runs"))))
