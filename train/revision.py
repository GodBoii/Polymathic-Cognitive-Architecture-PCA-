"""Fit a second-pass ranker using only additional passages and first-pass predictions."""
from pathlib import Path
import json

import torch

from model_core.revision import reconsider,revise
from scripts.recheck_spans import rows
from train.abstention import fit


def examples(folder,part,competition,abstain):
    more = torch.load(folder/f"recheck{part}.pt",weights_only=True)
    for (q,a,items),(query,ref,new) in zip(rows(folder,part),more,strict=True):
        if (q,a)!=(query,ref):
            raise ValueError("Second-pass cache mismatch")
        first,options,x = reconsider(q,items,new,competition,abstain)
        yield a,first,options,x


def calibrate(dev,weights):
    # Penalize a new nonmatch by one quarter of the reward for an exact answer.
    def utility(t):
        head = dict(weights,threshold=t)
        values = [(a,revise(first,opts,x,head).render()["answer"]) for a,first,opts,x in dev]
        correct = sum(a==v for a,v in values)
        emitted = sum(v is not None for _,v in values)
        return 5*correct-emitted,-emitted
    return max([i/100 for i in range(5,101)],key=utility)


def check(data,model):
    report = dict(n=len(data),previous=0,previous_exact=0,emitted=0,exact=0,
                  recovered=0,fixed=0,lost=0,new_errors=0,withdrawn_errors=0,wrong_to_wrong=0)
    for a,first,options,x in data:
        old = first.render()["answer"]
        new = revise(first,options,x,model).render()["answer"]
        report["previous"] += old is not None
        report["previous_exact"] += old==a
        report["emitted"] += new is not None
        report["exact"] += new==a
        report["recovered"] += old is None and new==a
        report["fixed"] += old not in (None,a) and new==a
        report["lost"] += old==a and new!=a
        report["new_errors"] += old is None and new not in (None,a)
        report["withdrawn_errors"] += old not in (None,a) and new is None
        report["wrong_to_wrong"] += old not in (None,a) and new not in (None,a,old)
    print(json.dumps(report),flush=True)


def run(folder):
    torch.manual_seed(205)
    torch.set_num_threads(2)
    competition,abstain = [torch.load(folder/f"{name}.pt",weights_only=True)
                           for name in ("competition","abstain")]
    def split(part):
        return examples(folder,part,competition,abstain)
    head = fit(((a,opts,x) for a,_,opts,x in split(0)),removal=.2)
    dev = list(split(1))
    head["threshold"] = calibrate(dev,head)
    print("Threshold",head["threshold"])
    check(dev,head)
    torch.save(head,folder/"revision.pt")
    check(list(split(2)),head)


if __name__=="__main__":
    run(Path("train/runs/private"))
