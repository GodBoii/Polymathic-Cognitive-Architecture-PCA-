"""Package the diagnostic and correction heads without modifying their parent."""
from pathlib import Path
import torch

from data_pipeline.omni_fetch import checksum


def package(folder):
    path = folder/"linked.pt"
    state = torch.load(path,weights_only=True,map_location="cpu")
    state["review_from"] = checksum(path)
    # Keep the prior planner. Only video output weights from the temporal trial transfer.
    trial = torch.load(folder/"temporal.pt",weights_only=True,map_location="cpu",mmap=True)
    if trial["review_from"]!=state["review_from"]:
        raise ValueError("Incompatible temporal trial")
    for key in state["model"]:
        if key.startswith("core.video_head.") or key=="core.queries.video":
            state["model"][key] = trial["model"][key]
    for name in ("diagnosis","revision"):
        state[name] = torch.load(folder/(name+".pt"),weights_only=True,map_location="cpu")
    temporary = folder/"review.tmp"
    torch.save(state,temporary)
    temporary.replace(folder/"review.pt")


if __name__=="__main__":
    package(Path("train/runs/private"))
