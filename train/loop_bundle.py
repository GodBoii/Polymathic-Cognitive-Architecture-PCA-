"""Join the validated middle-loop adapter and the transition model with the unchanged parent."""
from pathlib import Path
import torch

from data_pipeline.omni_fetch import checksum


def package(folder):
    torch.set_num_threads(2)
    path = folder/"verified_choice.pt"
    parent = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    state = torch.load(folder/"middle.pt",map_location="cpu",weights_only=True,mmap=True)
    if state["model"].keys()!=parent["model"].keys() or any(
            not torch.equal(v,parent["model"][k]) for k,v in state["model"].items()):
        raise ValueError("Encoder or shared task parameters changed")
    parent["loop"] = state["loop"]
    parent["loop"]["variants"] = torch.load(folder/"loop_modes.pt",weights_only=True,map_location="cpu")
    parent["loop"]["edges"] = torch.load(folder/"edge_loop.pt",weights_only=True,map_location="cpu")
    parent["loop"]["years"] = torch.load(folder/"extra_years.pt",weights_only=True,map_location="cpu")
    parent["loop"]["parent"] = checksum(path)
    tmp = folder/"loop.tmp"
    torch.save(parent,tmp)
    tmp.replace(folder/"loop.pt")


if __name__=="__main__":
    package(Path("train/runs/private"))
