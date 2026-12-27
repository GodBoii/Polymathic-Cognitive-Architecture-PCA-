"""Evaluate novel pairs separately from in-sample entity memorization."""
from collections import Counter
from datetime import date
import json
from pathlib import Path
import random

import torch

from model_core.library import open_index
from model_core.timeline import Timeline


def run(folder):
    db = open_index(folder/"encyclopedia.sqlite")
    memory = Timeline(folder/"dates.pt")
    rng = random.Random(40)
    counts = Counter()
    try:
        for _ in range(500):
            a,b = rng.sample(memory.rows,2)
            dates = [date.fromisoformat(x).toordinal() for x in (*a[1:3],*b[1:3])]
            s,t,u,v = dates
            queries = [
                (f"Did {a[0]} and {b[0]} live at the same time?", "no" if t<u or v<s else "yes"),
                (f"Who lived longer, {a[0]} or {b[0]}?", a[0] if t-s>v-u else b[0] if t-s<v-u else "equal"),
                (f"How many calendar years between the births of {a[0]} and {b[0]}?",
                 str(abs(int(a[1][:4])-int(b[1][:4]))))]
            for q,expected in queries:
                verdict = memory.plan(db,q)
                answer = verdict.render()["answer"] if verdict else None
                counts["n"] += 1
                counts["correct"] += answer==expected
                counts["abstained"] += answer is None
        return counts
    finally:
        db.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(Path("train/runs/library"))))
