"""Re-read retrieved documents without test labels in the training cache."""
from pathlib import Path
import torch

from data_pipeline.omni_fetch import checksum
from model_core.inference import Session
from train.evidence_rank import predict


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    path = root/"contrast/selected.pt"
    with Session(path,device="cuda") as session:
        for part in (0,1):
            rows = predict(session,root,part)
            target = root/f"library/reads-{part}.pt"
            torch.save(dict(parent=checksum(path),rows=rows),target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
            print(part,len(rows),flush=True)
