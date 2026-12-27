"""Add source-deletion negatives and protect the stronger of two prior reader decisions."""
import json
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from data_pipeline.omni_fetch import checksum
from model_core.arbitration import inputs
from model_core.reasoning import Verdict
from model_core.revision import EXTRA_SUPPORT,reconsider,revise
from train.arbitration import fit,report


def groups(folder,part,state,remove=False):
    records = torch.load(folder/f"arbitration{part}.pt",weights_only=True)
    for question,truth,draft,options,x,items in records:
        if remove:
            blocked = {r["doc"]["source"] for r in items if normalize(truth) in normalize(r["doc"]["context"])}
            if not blocked:
                continue
            items = [r for r in items if r["doc"]["source"] not in blocked]
            base = [r for r in items if not r["doc"].get("recheck")]
            new = [r for r in items if r["doc"].get("recheck")]
            first,options,x = reconsider(question,base,new,state["competition"],state["abstain"])
        else:
            answer = draft["answer"] or ""
            first = Verdict("library","cache",answer,(0,len(answer)) if answer else None,
                            1,"draft",draft["score"])
        if options and x[:,EXTRA_SUPPORT].bool().any():
            previous = revise(first,options,x,state["revision"])
            features,old = inputs(question,previous,options,x,items,state["revision"])
            yield truth,previous,options,x,features,old


def calibrate(dev,removed,model):
    def utility(pair):
        head = dict(model,accept=pair[0],keep=pair[1])
        counts = report(dev,head)
        false = report(removed,head)["attempts"]
        return 5*counts["exact"]-counts["attempts"]-3*counts["lost"]-false,-false
    choices = [(a/100,k/100) for a in range(20,61,5) for k in (5,10,15,20)]
    accept,keep = max(choices,key=utility)
    model.update(accept=accept,keep=keep,anchor="review")


def run(folder):
    torch.set_num_threads(2)
    torch.manual_seed(442)
    path = folder/"review.pt"
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    def prepare(part):
        return [list(groups(folder,part,state,remove)) for remove in (False,True)]
    train,negative = prepare(0)
    print(json.dumps(dict(train=len(train),removed=len(negative))),flush=True)
    model = fit(train+negative,penalty=2.)
    dev,removed = prepare(1)
    calibrate(dev,removed,model)
    print(json.dumps(dict(dev=report(dev,model),removed=report(removed,model),
                          keep=model["keep"],accept=model["accept"])),flush=True)
    state.update(arbitration=model,arbitration_from=checksum(path))
    tmp = folder/"verified_choice.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"verified_choice.pt")
    test,withheld = prepare(2)
    print(json.dumps(dict(test=report(test,model),removed=report(withheld,model))),flush=True)


if __name__=="__main__":
    run(Path("train/runs/private"))
