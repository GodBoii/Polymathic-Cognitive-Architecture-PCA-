"""Score identical passages with a frozen second reader, without passing labels."""
from pathlib import Path
import json

import torch

from data_pipeline.evidence import normalize
from model_core.second_read import Expert


def score(reader, samples):
    rows, pairs = [], []
    for q, a, _, options, _, items in samples:
        docs = {(r["doc"]["source"], r["doc"]["context"]):r["doc"] for r in items}
        old = {normalize(r["answer"]) for r in items}
        allowed = {normalize(r["answer"]) for r in items if r["allowed"]}
        selected = {normalize(r["answer"]) for r in options}
        label = normalize(a)
        audit = [any(label in normalize(d["context"]) for d in docs.values()),
                 label in old, label in allowed, label in selected]
        rows.append([q, a, audit, []])
        for d in docs.values():
            pairs.append((len(rows)-1, q, d, allowed))
    pairs.sort(key=lambda r:len(r[2]["context"]))
    for i in range(0,len(pairs),24):
        batch = pairs[i:i+24]
        predictions = reader.read([(q,d) for _,q,d,_ in batch])
        for (index,_,_,allowed), answers in zip(batch,predictions,strict=True):
            for entry in answers:
                entry["features"].append(int(normalize(entry["answer"]) in allowed))
            rows[index][-1].extend(answers)
        if i%2400==0:
            print(i,len(pairs),flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = Path("train/runs/private")
    reader = Expert()
    for part in (1,0,2):
        samples = torch.load(folder/f"arbitration{part}.pt",weights_only=True)
        rows = score(reader,samples)
        path = folder/f"expert{part}.json"
        path.with_suffix(".tmp").write_text(json.dumps(rows),encoding="utf8")
        path.with_suffix(".tmp").replace(path)
        print(part,len(rows),flush=True)
