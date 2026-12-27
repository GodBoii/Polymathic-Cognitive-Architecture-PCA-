"""Run the actual offline pipeline on all English MKQA test questions."""
from collections import Counter
import argparse
import json
from pathlib import Path

import torch

from model_core.inference import Session,preferred_bundle
from scripts.knowledge_audit import questions


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,default=preferred_bundle())
    args = parser.parse_args()
    with Session(args.bundle,device="cuda",library=root/"library") as session:
        for q in ["When was Marie Curie born?","How old was Albert Einstein when he died?",
                  "Who was born earlier, Marie Curie or Albert Einstein?"]:
            output = session.plan(q).render()
            print(json.dumps(dict(question=q,**output)),flush=True)
        counts = Counter()
        for question,truth in questions(root,session.sp,2):
            result = session.plan(question)
            answer = result.render()["answer"]
            counts["n"] += 1
            counts["emitted"] += answer is not None
            counts["correct"] += answer==truth
            counts[result.reason] += 1
        print(json.dumps(counts))
