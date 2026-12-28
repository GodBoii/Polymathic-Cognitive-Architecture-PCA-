"""Calibrate an optional wider attempt rate on development, without using reporting labels."""
from pathlib import Path
import json

import torch

from model_core.native_paths import Facts
from model_core.native_policy import route
from model_core.native_votes import choose,restore
from scripts.native_qa import audit
from train.native_policy import load


def calibrate(rows,facts,net,rate):
    scores = []
    fixed = 0
    for q,_,trace in rows:
        result = route(q,facts)
        if result:
            fixed += int(result["answer"] is not None)
        else:
            search = choose(trace,net,0.)["search"]
            if "score" in search:
                scores.append(search["score"])
    target = round(len(rows)*rate)-fixed
    if target<=0 or not scores:
        return 1.
    return sorted(scores,reverse=True)[min(target,len(scores))-1]


def run(root):
    torch.set_num_threads(2)
    folder = root/"native"
    net,narrow = restore(folder)
    facts = Facts(root)
    try:
        dev = load(folder,"dev")
        wide = calibrate(dev,facts,net,52/340)
        print("thresholds",narrow,wide,flush=True)
        (folder/"budget.json").write_text(json.dumps(dict(threshold=wide)),encoding="utf8")
        for part in ("dev","test","transfer"):
            rows = load(folder,part)
            for name,threshold in (("selected",narrow),("wider",wide)):
                print(part,name,json.dumps(audit(rows,facts,(net,threshold))),flush=True)
    finally:
        facts.close()


if __name__=="__main__":
    run(Path("train/runs"))
