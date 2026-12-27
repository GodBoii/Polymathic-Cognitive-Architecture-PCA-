"""Hold the passage fixed and change the question. Count switches to a different correct fact."""
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

import torch

from model_core.contrast import Contrast,describe
from model_core.reader import words


@torch.inference_mode()
def compare(path,net,scale):
    grouped = defaultdict(list)
    counts = Counter()
    for line in path.read_text(encoding="utf8").splitlines():
        passage,q,refs,pairs,rank,_,_ = json.loads(line)
        tokens = words(passage)
        def answer(i):
            start,end = pairs[i]
            return passage[tokens[start].start():tokens[end].end()]
        scores = torch.tensor(rank)
        adjustment = net(torch.tensor(describe(passage,q,pairs),dtype=torch.float32))
        original = answer(int(scores.argmax()))
        revised = answer(int((scores+scale*adjustment).argmax()))
        grouped[passage].append((set(refs),original,revised))
        if original!=revised:
            counts["changed"] += 1
            if revised in refs and original not in refs:
                counts["fixed"] += 1
            if original in refs and revised not in refs:
                counts["broken"] += 1
    for group in grouped.values():
        for left,right in combinations(group,2):
            if left[0] & right[0]:
                continue
            counts["pairs"] += 1
            for i,method in [(1,"base"),(2,"new")]:
                counts[method+"_same"] += left[i]==right[i]
                counts[method+"_both_correct"] += left[i] in left[0] and right[i] in right[0]
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs/contrast")
    weights = torch.load(root/"selected.pt",map_location="cpu",weights_only=True)["contrast"]
    net = Contrast().eval()
    net.load_state_dict(weights["weights"])
    for name in ("test","external"):
        print(json.dumps({name:compare(root/(name+".jsonl"),net,weights["scale"])}),flush=True)
