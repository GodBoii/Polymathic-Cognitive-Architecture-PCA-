"""Compare identical question-only inputs before and after open graph routing."""
from collections import Counter
import json
from pathlib import Path
import random
import argparse

import torch

from model_core.inference import Session
from scripts.knowledge_audit import questions


def check(parent,model,rows):
    counts = Counter()
    for q,truth in rows:
        expected = truth if isinstance(truth,set) else {truth}
        old = parent.plan(q).render()
        new = model.plan(q).render()
        a,b = old["answer"],new["answer"]
        counts["n"] += 1
        counts["previous"] += a in expected
        counts["previous_attempts"] += a is not None
        counts["exact"] += b in expected
        counts["attempts"] += b is not None
        counts["lost"] += a in expected and b not in expected
        counts["gained"] += a not in expected and b in expected
        counts["graph"] += new["method"]=="natural"
        counts["graph_exact"] += new["method"]=="natural" and b in expected
        counts["previous_docs"] += old.get("passages_read",0)
        counts["docs"] += new.get("passages_read",0)
        if "operations" in new:
            counts[" / ".join(new["operations"])] += 1
        if counts["n"]%100==0:
            print(json.dumps(counts),flush=True)
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer",action="store_true")
    args = parser.parse_args()
    root = Path("train/runs")
    with (Session(root/"private/staged.pt",device="cuda",library=root/"library") as old,
          Session(root/"private/natural.pt",device="cuda",library=root/"library") as new):
        rows = questions(root,new.sp,2)
        if args.transfer:
            from scripts.independent_qa import sample
            rows = [(q,a) for _,q,a in random.Random(1984).sample(sample(root,fresh=True),128)]
        print(json.dumps(check(old,new,rows)),flush=True)
