"""Measure evidence coverage separately from model-only and retrieved QA performance."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from model_core.inference import Session,preferred_bundle
from model_core.researcher import read,select,usable
from scripts.knowledge_audit import questions


def run(session,root,part):
    rows = [json.loads(line) for line in (root/f"library/retrieved-{part}.jsonl").read_text().splitlines()]
    outputs = [[] for _ in rows]
    pairs = [(i,(r["question"],d)) for i,r in enumerate(rows)
             for d in usable(r["question"],r["candidates"])]
    pairs.sort(key=lambda pair:len(pair[1][1]["context"]))
    for start in range(0,len(pairs),32):
        chunk = pairs[start:start+32]
        preds = read(session,[v for _,v in chunk])
        for (i,_),pred in zip(chunk,preds):
            outputs[i].append(pred)
    # Load reference answers only after all retrieval and neural predictions finish.
    truth = list(questions(root,session.sp,part))
    totals = Counter()
    cutoffs = [.35,.5,.65,.8,.9]
    for row,results,(q,a) in zip(rows,outputs,truth,strict=True):
        assert q==row["question"]
        totals["n"] += 1
        totals["retrieved"] += bool(row["candidates"])
        totals["read"] += bool(results)
        totals["substring"] += any(normalize(a) in normalize(d["context"]) for d in row["candidates"])
        totals["reader_exact_available"] += any(r["answer"]==a for r in results)
        for cutoff in cutoffs:
            value = select(q,results,cutoff).render()["answer"]
            totals[f"{cutoff}_emitted"] += value is not None
            totals[f"{cutoff}_correct"] += value==a
    print(json.dumps(dict(part=part,totals=totals)),flush=True)


if __name__=="__main__":
    root = Path("train/runs")
    torch.set_num_threads(2)
    with Session(preferred_bundle(),device="cuda") as session:
        for part in (1,2):
            run(session,root,part)
