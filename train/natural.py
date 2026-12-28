"""Package the natural question ranker and learned search policy independently of earlier bundles."""
from pathlib import Path
import torch

from data_pipeline.omni_fetch import checksum


def package(folder):
    path = folder/"staged.pt"
    state = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    for name,source in (("natural","free_program"),("choice","choice")):
        state[name] = torch.load(folder/(source+".pt"),weights_only=True,map_location="cpu")
    state["natural_parent"] = checksum(path)
    tmp = folder/"natural.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"natural.pt")


if __name__=="__main__":
    package(Path("train/runs/private"))
