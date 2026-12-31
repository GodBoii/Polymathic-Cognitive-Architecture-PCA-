"""Observe the outcome of each reformulation without giving labels to search."""
import json
from pathlib import Path

import torch

from model_core.native_reader import Native
from model_core.rediscovery import ACTIONS,Expansion,alternatives
from train.native_policy import load


def run(root):
    torch.set_num_threads(2)
    native = Native(root,"cuda")
    engine = Expansion(root/"library")
    folder = root/"native"
    try:
        for part in ("train","dev","test","transfer"):
            path = folder/f"retry-{part}.jsonl"
            with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
                for i,(q,_,trace) in enumerate(load(folder,part),1):
                    queries = alternatives(q,trace)
                    branches = {a:engine.collect(native,q,trace,a,queries[a]) for a in ACTIONS}
                    print(json.dumps([q,branches]),file=out)
                    if i%150==0:
                        print(part,i,flush=True)
            path.with_suffix(".tmp").replace(path)
            print(part,"done",flush=True)
    finally:
        engine.close()
        native.close()


if __name__=="__main__":
    run(Path("train/runs"))
