"""Trace the English benchmark through retrieval before checking candidate quality."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline.evidence import lookup, normalize
from model_core.inference import Session


def questions(root,sp,part):
    with np.load(root/"knowledge/examples.npz") as data:
        ix = np.flatnonzero((data["split"]==part)&(data["language"]=="en"))
        ids,starts = data["ids"][ix],data["starts"][ix]
    for row,n in zip(ids,starts):
        seq = row.tolist()
        yield sp.decode(seq[:n]).removeprefix("Question: ").removesuffix(" Answer:"),sp.decode(seq[n:seq.index(2)])


def audit(session,rows):
    totals = Counter()
    for q,ref in rows:
        totals["n"] += 1
        record = lookup(session.db,q)
        totals["exact_lookup"] += int(record is not None and "answer" in record)
        totals["reference"] += session.reference.plan(q) is not None
        result = session.plan(q)
        totals[result.reason] += 1
        if record and "context" in record:
            totals["passage"] += 1
            totals["reference_substring"] += normalize(ref) in normalize(record["context"])
        value = result.render()["answer"]
        if value:
            totals["emitted"] += 1
            totals["correct"] += value==ref
    return totals


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    with Session(root/"contrast/selected.pt") as session:
        for part in (1,2):
            print(json.dumps(dict(part=part,counts=audit(session,questions(root,session.sp,part)))),flush=True)
