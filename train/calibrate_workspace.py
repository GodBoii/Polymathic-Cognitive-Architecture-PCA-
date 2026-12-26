"""Select a conservative operating point using only the article development partition."""
import json
from pathlib import Path
import random

import sentencepiece as spm
import torch

from model_core.workspace import IntegratedPCA, decision
from train.workspace import cache, examples, evaluate


def operating_point(confidence, correct, positive, minimum=100):
    # Require at least 70% exact across emitted answers, including false accepts.
    grid = torch.arange(1,100,device=positive.device)/100
    accepted = confidence[:,None] >= grid
    count = accepted.sum(0)
    hits = (accepted & correct[:,None]).sum(0)
    safe = (count>=minimum) & (hits>=.70*count) & (accepted[~positive].float().mean(0)<=.01)
    if not safe.any():
        raise ValueError("No supported operating point")
    return float(grid[count.masked_fill(~safe,-1).argmax()])


@torch.inference_mode()
def calibrate(root):
    torch.set_num_threads(2)
    folder = root/"integrated"
    state = torch.load(folder/"model.pt",weights_only=True,map_location="cpu")
    model = IntegratedPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.eval().cuda()
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    _,dev,test = examples(root,sp)
    for rows in [dev,test]:
        random.Random(82).shuffle(rows)
    data = cache(model,sp,dev,"cuda")
    *inputs,y,pos = data
    winner,confidence = decision(model.workspace(*inputs))
    correct = y.gather(1,winner[:,None]).flatten()
    threshold = operating_point(confidence,correct,pos)
    print(json.dumps(dict(dev=evaluate(model.workspace,data,threshold))),flush=True)
    data = cache(model,sp,test,"cuda")
    print(json.dumps(dict(test=evaluate(model.workspace,data,threshold),
                          swapped=evaluate(model.workspace,data,threshold,shuffle=True))),flush=True)
    state["strict_threshold"] = threshold
    torch.save(state,folder/"calibrated.tmp")
    (folder/"calibrated.tmp").replace(folder/"model.pt")


if __name__=="__main__":
    calibrate(Path("train/runs"))
