"""Select operating points using development labels. Never read the two reporting sets."""
import hashlib
import json
from pathlib import Path

import torch

from model_core.meaning_qa import inspect,restore,select
from model_core.verified_discovery import Verified,decide
from scripts.verify_answers import cases
from train.semantic_loop import support


def counts(rows,settings):
    metrics = dict(n=0,parent=0,parent_attempts=0,exact=0,attempts=0,gained=0,lost=0)
    for truth,base,options in rows:
        new = select(base,options,**settings)["answer"]
        old = base["answer"]
        metrics["n"] += 1
        metrics["parent"] += old in truth
        metrics["parent_attempts"] += old is not None
        metrics["exact"] += new in truth
        metrics["attempts"] += new is not None
        metrics["gained"] += old not in truth and new in truth
        metrics["lost"] += old in truth and new not in truth
    return metrics


def choose(rows):
    def utility(config):
        r = counts(rows,config)
        return (5*r["exact"]-r["attempts"]-3*r["lost"],r["exact"],-r["attempts"])
    return max((dict(threshold=t/100,margin=m/100,minimum=v/100)
                for t in range(60,101,4) for m in (0,4,8,12) for v in (0,10,25,40)),key=utility)


@torch.inference_mode()
def cutoff(model,folder):
    data = torch.load(folder/"mnli-1.pt",map_location="cuda",weights_only=True)
    pred = torch.cat([support(*model(x)) for x in data["x"].split(256)])
    pos = data["y"].eq(0)
    def balanced(t):
        return float(((pred[pos]>=t).float().mean()+(pred[~pos]<t).float().mean())/2)
    threshold = max([t/100 for t in range(10,91)],key=balanced)
    print("development NLI",threshold,balanced(threshold),flush=True)
    return threshold


def run(root):
    torch.set_num_threads(2)
    folder = root/"meaning"
    net = restore(folder,"cuda")
    nli = cutoff(net,folder)
    parent = Verified(root)
    config = json.loads((root/"native/proof-settings.json").read_text())
    rows = []
    try:
        for part in ("check","dev"):
            for q,truth,_,bundle,_,_,_,trace,_ in cases(parent,root/"native",part):
                rows.append((truth,decide(bundle,**config),inspect(net,q,trace)))
            print(part,len(rows),flush=True)
    finally:
        parent.close()
    settings = choose(rows)
    print("QA development",settings,counts(rows,settings),flush=True)
    state = dict(nli=nli,qa=settings,weights=hashlib.sha256((folder/"meaning.pt").read_bytes()).hexdigest())
    path = folder/"frozen.json"
    if path.exists() and json.loads(path.read_text())!=state:
        raise ValueError("Use a new experiment directory to change frozen settings")
    path.write_text(json.dumps(state),encoding="utf8")


if __name__=="__main__":
    run(Path("train/runs"))
