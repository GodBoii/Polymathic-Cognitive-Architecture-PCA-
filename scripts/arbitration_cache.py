"""Freeze candidate features for fitting the review decision without repeating search."""
from pathlib import Path

import torch

from model_core.revision import reconsider
from scripts.recheck_spans import rows


def extract(folder,part,models):
    more = torch.load(folder/f"recheck{part}.pt",weights_only=True)
    for (q,a,items),(query,ref,new) in zip(rows(folder,part),more,strict=True):
        if (q,a)!=(query,ref):
            raise ValueError("Inconsistent question split")
        first,options,x = reconsider(q,items,new,models["competition"],models["abstain"])
        yield q,a,first.render(),options,x,items+new


if __name__=="__main__":
    torch.set_num_threads(2)
    folder = Path("train/runs/private")
    parent = torch.load(folder/"review.pt",map_location="cpu",weights_only=True,mmap=True)
    for part in (1,0,2):
        samples = list(extract(folder,part,parent))
        path = folder/f"arbitration{part}.pt"
        torch.save(samples,path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(part,len(samples),flush=True)
