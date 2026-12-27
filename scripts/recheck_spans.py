"""Reproduce first-pass inputs and cache additional passages without passing labels to search."""
from pathlib import Path

import torch

from model_core.inference import Session
from model_core.recheck import acquire,open_search
from scripts.english_spans import generate,report
from train.competition import merged


def rows(folder,part):
    archive = torch.load(folder/f"archive{part}.pt",weights_only=True)
    for (q,a,base),(question,truth,extra) in zip(merged(folder,part),archive,strict=True):
        if (q,a)!=(question,truth):
            raise ValueError("Inconsistent question cache")
        yield q,a,base+extra


def run(root):
    torch.set_num_threads(2)
    folder = root/"private"
    search = open_search(root/"library")
    try:
        with Session(folder/"linked.pt",device="cuda",library=root/"library") as s:
            for part in (1,2,0):
                base = list(rows(folder,part))
                docs = [acquire(search,s.archive.articles,q,[v["doc"] for v in items])
                        for q,_,items in base]
                result = generate(s,None,[(q,a) for q,a,_ in base],candidates=docs)
                report(result)
                report([(q,a,v+extra) for (q,a,v),(_,_,extra) in zip(base,result,strict=True)])
                path = folder/f"recheck{part}.pt"
                torch.save(result,path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
    finally:
        search.close()


if __name__=="__main__":
    run(Path("train/runs"))
