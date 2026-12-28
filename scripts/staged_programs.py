"""Check early exits and corrections on held relation paths, including plausible wrong roles."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.loop_questions import dataset,programs
from model_core.inference import Session
from model_core.program_stages import program_ids
from scripts.loop_check import grounded
from train.middle_loop import batch


@torch.inference_mode()
def audit(loop):
    rows = dataset(programs()[2],453,48)
    x,y = batch(rows,loop.device)
    counts = Counter()
    for ids,gold in zip(x,y):
        data = ids[ids.ne(0)][None]
        result = loop.stages(loop.blocks,loop.reader,data,adaptive=True)
        depth = 1+int("binding" in result)+int("valid" in result)
        counts["n"] += 1
        counts["passes"] += depth
        counts[f"exit_{depth}"] += 1
        counts["adaptive_exact"] += int(program_ids(result)[0].eq(gold).all())
    # Exchange two active steps. No random invalid labels or changed path length.
    swapped = y.clone()
    swapped[:,0],swapped[:,1] = y[:,1],y[:,0]
    results = []
    for i in range(0,len(x),64):
        results.append(loop.stages(loop.blocks,loop.reader,x[i:i+64],proposal=swapped[i:i+64]))
    predictions = torch.cat([r["corrected"].argmax(-1) for r in results])
    flagged = torch.cat([r["valid"]<0 for r in results])
    changed = swapped.ne(y)
    repaired = torch.where(flagged,predictions,swapped)
    counts["changed_steps"] = int(changed.sum())
    counts["caught"] = int((flagged&changed).sum())
    counts["false_flags"] = int((flagged&~changed).sum())
    counts["reconstructed"] = int(repaired.eq(y).all(1).sum())
    return counts


if __name__=="__main__":
    root = Path("train/runs")
    torch.set_num_threads(2)
    with Session(root/"private/staged.pt",device="cuda",library=root/"library") as s:
        print(json.dumps(audit(s.loop)),flush=True)
        print(json.dumps(grounded(s,root/"library")),flush=True)
