"""Replay the title search on cached passage sets. Labels never enter expansion."""
from pathlib import Path

import torch

from model_core.acquisition import Archive
from model_core.inference import Session
from scripts.english_spans import generate,report
from train.competition import merged


def run(root):
    torch.set_num_threads(2)
    folder = root/"private"
    linker = torch.load(folder/"linker.pt",weights_only=True)
    archive = Archive(root/"library",linker)
    try:
        with Session(folder/"relations.pt",device="cuda") as session:
            for part in (1,2,0):
                rows = list(merged(folder,part))
                docs = []
                for q,_,items in rows:
                    base = {(r["doc"]["source"],r["doc"]["context"]):r["doc"] for r in items}
                    docs.append(archive.expand(q,base.values()))
                result = generate(session,None,[(q,a) for q,a,_ in rows],candidates=docs)
                report(result)
                report([(q,a,v+extra) for (q,a,v),(_,_,extra) in zip(rows,result,strict=True)])
                target = folder/f"archive{part}.pt"
                torch.save(result,target.with_suffix(".tmp"))
                target.with_suffix(".tmp").replace(target)
    finally:
        archive.close()


if __name__=="__main__":
    run(Path("train/runs"))
