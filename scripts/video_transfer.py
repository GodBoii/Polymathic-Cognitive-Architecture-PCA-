"""Check generated clips against a motion probe trained only on real training frames."""
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_media import WORDS
from model_core.inference import Session
from scripts.joint_check import generation


def motion(frames):
    delta = frames.diff(dim=1).mean(2)
    return F.normalize(F.avg_pool2d(delta,4).flatten(1),dim=1)


@torch.inference_mode()
def run(root,names=("pca","specialized","discovery","relations","motion","linked","temporal","review")):
    torch.set_num_threads(2)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    rng = random.Random(7)
    samples = [corpus.batch("video",32,rng,"cpu") for _ in range(30)]
    x = motion(torch.cat([s[0] for s in samples]))
    y = torch.cat([s[1] for s in samples])
    weights = torch.linalg.solve(x.T@x+.5*torch.eye(x.size(1)),x.T@F.one_hot(y,10).float())
    frames,labels,_ = corpus.batch("video",10,rng,"cpu",test=True,selected=corpus.indices["video"][1])
    def hits(batch,target):
        return int((motion(batch)@weights).argmax(1).eq(target).sum())
    print(json.dumps(dict(real=hits(frames,labels),n=len(labels))))
    for name in names:
        path = root/f"private/{name}.pt"
        if not path.exists():
            continue
        with Session(path) as s:
            clips = torch.cat([s.render_media(label)["video"] for label in WORDS])
            print(json.dumps(dict(name=name,probe=hits(clips,torch.arange(len(WORDS))),
                                  internal=generation(s))),flush=True)


if __name__=="__main__":
    run(Path("train/runs"))
