"""Compare the opt-in selector with prior policies, including questions without source passages."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from scripts.independent_qa import sample
from scripts.knowledge_audit import questions
from scripts.review_check import evaluate


def transfer(root,old,new):
    # Withhold all supplied articles. The offline indexes may cover some of these topics.
    rows = random.Random(1984).sample(sample(root,fresh=True),128)
    counts = Counter()
    for _,q,answers in rows:
        a = old.plan(q).render()["answer"]
        b = new.plan(q).render()["answer"]
        counts["n"] += 1
        counts["prior_attempts"] += a is not None
        counts["prior_exact"] += a in answers
        counts["attempts"] += b is not None
        counts["exact"] += b in answers
        counts["lost"] += a in answers and b not in answers
        counts["gained"] += a not in answers and b in answers
        if counts["n"]%32==0:
            print(json.dumps(counts),flush=True)
    return counts


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent",choices=("linked","review","verified_choice"),default="review")
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--model",choices=("selective","verified_choice","loop"),default="selective")
    args = parser.parse_args()
    root = Path("train/runs")
    torch.set_num_threads(2)
    with (Session(root/f"private/{args.parent}.pt",device="cuda",library=root/"library") as old,
          Session(root/f"private/{args.model}.pt",device="cuda",library=root/"library") as new):
        result = transfer(root,old,new) if args.transfer else evaluate(old,new,questions(root,new.sp,2))
        print(json.dumps(result),flush=True)
