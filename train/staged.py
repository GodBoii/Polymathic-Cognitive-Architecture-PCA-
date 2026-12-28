"""Package separately trained operations without modifying earlier checkpoint tensors."""
from pathlib import Path

import torch

from data_pipeline.omni_fetch import checksum


def package(folder):
    path = folder/"loop.pt"
    state = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    state["operations"] = torch.load(folder/"operations.pt",weights_only=True,map_location="cpu")
    state["loop"]["stages"] = torch.load(folder/"program_stages.pt",weights_only=True,map_location="cpu")
    state["staged_from"] = checksum(path)
    temporary = folder/"staged.tmp"
    torch.save(state,temporary)
    temporary.replace(folder/"staged.pt")


if __name__=="__main__":
    package(Path("train/runs/private"))
