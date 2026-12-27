"""Package the isolated heads, cross-document matcher and no-evidence ranker."""
from pathlib import Path

import torch

from data_pipeline.omni_fetch import checksum


def package(folder):
    torch.set_num_threads(2)
    state = torch.load(folder/"motion.pt",map_location="cpu",weights_only=True)
    if state["linked_from"]!=checksum(folder/"relations.pt"):
        raise ValueError("The motion model was trained with a different parent")
    # Keep the motion experiment separate. Its independent recognition score fell.
    parent = torch.load(folder/"relations.pt",map_location="cpu",weights_only=True,mmap=True)
    for key,value in parent["model"].items():
        if key.startswith("core.video_head.") or key=="core.queries.video":
            state["model"][key] = value
        elif not torch.equal(state["model"][key],value):
            raise ValueError("Existing model weight changed: "+key)
    for name in ("linker","abstain"):
        state[name] = torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True)
    tmp = folder/"linked.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"linked.pt")


if __name__=="__main__":
    package(Path("train/runs/private"))
