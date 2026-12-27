"""Recheck the exact deployed scoring and support thresholds against cached spans."""
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.contrast import Contrast,adjust
from model_core.reader import words
from model_core.reasoning import conflict
from model_core.workspace import decision


@torch.inference_mode()
def report(path,state):
    head = Contrast().eval()
    head.load_state_dict(state["contrast"]["weights"])
    _,_,power,threshold = state["selection"]
    metrics = {"normal":Counter(),"strict":Counter()}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            p,q,refs,pairs,rank,check,relation = json.loads(line)
            trace = [(torch.tensor([rank]),torch.tensor([check]),torch.tensor([relation]))]
            result = adjust(trace,head,state["contrast"]["scale"],p,q,torch.tensor([pairs]))
            tokens = words(p)
            for mode,exponent,cutoff in [("normal",power,threshold),("strict",1.,state["strict_threshold"])]:
                count = metrics[mode]
                count["n"] += 1
                winner,score = decision(result,exponent)
                if score.item()<cutoff or conflict(q,p):
                    continue
                a,b = pairs[winner.item()]
                answer = p[tokens[a].start():tokens[b].end()]
                count["accepted"] += 1
                count["correct"] += answer in refs
    return metrics


if __name__=="__main__":
    torch.set_num_threads(1)
    folder = Path("train/runs/contrast")
    state = torch.load(folder/"selected.pt",map_location="cpu",weights_only=True,mmap=True)
    for name in ("test","external"):
        print(json.dumps({name:report(folder/(name+".jsonl"),state)}),flush=True)
