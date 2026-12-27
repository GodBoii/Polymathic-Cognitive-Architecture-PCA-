"""Paired end-to-end comparison. References never enter either inference call."""
from collections import Counter
from pathlib import Path
import json

import torch

from model_core.inference import Session
from scripts.knowledge_audit import questions


def evaluate(previous,current,rows):
    results = Counter()
    reasons = Counter()
    for q,a in rows:
        old = previous.plan(q).render()["answer"]
        result = current.plan(q).render()
        new = result["answer"]
        reasons[result.get("diagnosis","other paths")] += 1
        results["total"] += 1
        results["old_attempts"] += old is not None
        results["old_exact"] += old==a
        results["new_attempts"] += new is not None
        results["new_exact"] += new==a
        results["corrected"] += old not in (a,None) and new==a
        results["recovered"] += old is None and new==a
        results["lost_to_abstention"] += old==a and new is None
        results["lost_to_replacement"] += old==a and new not in (a,None)
        results["withdrawn_errors"] += old not in (a,None) and new is None
        results["new_errors"] += old is None and new not in (a,None)
        results["different_nonmatch"] += old not in (None,a) and new not in (None,old,a)
        if results["total"]%100==0:
            print(json.dumps(results),flush=True)
    return dict(comparison=results,diagnoses=reasons)


if __name__=="__main__":
    root = Path("train/runs")
    torch.set_num_threads(2)
    with (Session(root/"private/linked.pt",device="cuda",library=root/"library") as old,
          Session(root/"private/review.pt",device="cuda",library=root/"library") as new):
        print(json.dumps(evaluate(old,new,questions(root,new.sp,2))),flush=True)
