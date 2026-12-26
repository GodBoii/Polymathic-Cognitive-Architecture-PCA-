"""Produce one portable checkpoint containing the model, tokenizer and local memory."""
from pathlib import Path
import torch

from data_pipeline.omni_fetch import checksum
from model_core.workspace import IntegratedPCA


def pack(root):
    folder = root/"integrated"
    state = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
    recovery = root/"recovery"
    memory = torch.load(recovery/"semantic.pt",map_location="cpu",weights_only=True)
    if memory["model"] != checksum(recovery/"recall.pt"):
        raise ValueError("Semantic vectors have a different encoder")
    recall = torch.load(recovery/"recall.pt",map_location="cpu",weights_only=True)
    if any(not torch.equal(state["model"]["recall."+k],v) for k,v in recall.items()):
        raise ValueError("Retrained decoder needs a new workspace")
    if state["evidence"] != checksum(recovery/"evidence.sqlite"):
        raise ValueError("Evidence changed after training")
    model = IntegratedPCA(**state["config"])
    model.load_state_dict(state["model"])
    state["database"] = (recovery/"evidence.sqlite").read_bytes()
    state["semantic"] = memory
    path = folder/"pca.pt"
    torch.save(state,path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(path, path.stat().st_size, "bytes",sum(p.numel() for p in model.parameters()),"parameters")


if __name__=="__main__":
    torch.set_num_threads(2)
    pack(Path("train/runs"))
