"""Delete answer-bearing URLs from the cached search results before recomputing all features."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from model_core.revision import reconsider,revise
from model_core.arbitration import arbitrate
from scripts.recheck_spans import rows


def audit(folder,selector=None):
    heads = [torch.load(folder/(name+".pt"),weights_only=True)
             for name in ("competition","abstain","revision")]
    more = torch.load(folder/"recheck2.pt",weights_only=True)
    result = Counter()
    for (q,truth,base),(query,ref,new) in zip(rows(folder,2),more,strict=True):
        if (q,truth)!=(query,ref):
            raise ValueError("Question order changed")
        def contains(row):
            return normalize(truth) in normalize(row["doc"]["context"])
        if not any(contains(row) for row in base+new):
            continue
        blocked = {row["doc"]["source"] for row in base+new if contains(row)}
        def exclude(items):
            return [r for r in items if r["doc"]["source"] not in blocked]
        first,options,x = reconsider(q,exclude(base),exclude(new),*heads[:2])
        after = revise(first,options,x,heads[2])
        if selector is not None:
            chosen = arbitrate(q,first,options,x,exclude(base)+exclude(new),heads[2],selector)
            result["selector_emitted"] += bool(chosen.bounds)
        result["groups"] += 1
        result["first_emitted"] += bool(first.bounds)
        result["final_emitted"] += bool(after.bounds)
        result["withdrawn"] += bool(first.bounds and not after.bounds)
        result["new"] += bool(not first.bounds and after.bounds)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",choices=("selective","verified_choice"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = Path("train/runs/private")
    head = None
    if args.model:
        head = torch.load(folder/(args.model+".pt"),map_location="cpu",
                          mmap=True,weights_only=True)["arbitration"]
    print(json.dumps(audit(folder,head)))
