"""Paired live checks with full search and learned early exits."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from scripts.knowledge_audit import questions


def check(session,examples):
    counts = Counter()
    for q,truth in examples:
        session.force_review = False
        policy = session.plan(q).render()
        session.force_review = True
        try:
            full = session.plan(q).render()
        finally:
            session.force_review = False
        a,b = full["answer"],policy["answer"]
        counts["questions"] += 1
        answers = truth if isinstance(truth,set) else {truth}
        counts["full_exact"] += a in answers
        counts["full_attempts"] += a is not None
        counts["policy_exact"] += b in answers
        counts["policy_attempts"] += b is not None
        counts["lost"] += a in answers and b not in answers
        counts["gained"] += b in answers and a not in answers
        if "operations" in policy:
            counts["routed"] += 1
            counts[policy["operations"][-1]] += 1
            counts["full_docs"] += full["passages_read"]
            counts["policy_docs"] += policy["passages_read"]
            counts["optional_searches"] += 2
            counts["saved"] += max(0,3-len(policy["operations"]))
        if counts["questions"]%100==0:
            print(json.dumps(counts),flush=True)
    return counts


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--cautious",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("train/runs")
    with Session(root/"private/staged.pt",device="cuda",library=root/"library") as s:
        s.stop_settings = s.cautious_settings if args.cautious else s.budget_settings
        examples = questions(root,s.sp,2)
        if args.transfer:
            from scripts.independent_qa import sample
            examples = [(q,a) for _,q,a in random.Random(1984).sample(sample(root,fresh=True),128)]
        print(json.dumps(check(s,examples)),flush=True)
