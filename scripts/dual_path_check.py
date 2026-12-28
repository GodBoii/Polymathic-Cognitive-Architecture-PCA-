"""Test role swaps, reversed comparisons and missing paths on historical film records."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.typed_facts import key
from model_core.inference import Session


def check(session,limit=100):
    totals = Counter()
    seen = set()
    titles = session.typed.execute("SELECT subject FROM facts WHERE kind='director' ORDER BY rowid")
    for (name,) in titles:
        if name in seen or key(name)!=name.casefold():
            continue
        seen.add(name)
        credits = session.typed.execute("SELECT kind,object FROM facts WHERE key=? AND subject=?",
                                        (key(name),name)).fetchall()
        groups = [{v for k,v in credits if k==role} for role in ("director","musicComposer")]
        if any(len(g)!=1 for g in groups) or groups[0]==groups[1]:
            continue
        people = [next(iter(g)) for g in groups]
        values = [session.loop.dates.execute(
            "SELECT object FROM facts WHERE key=? AND subject=? AND kind='birthDate'",
            (key(person),person)).fetchall() for person in people]
        if any(len(v)!=1 for v in values) or values[0]==values[1]:
            continue
        earlier = min(range(2),key=values.__getitem__)
        totals["titles"] += 1
        for direction,target in (("earlier",people[earlier]),("later",people[1-earlier])):
            for left,right in (("director","composer"),("composer","director")):
                q = f"Who was born {direction}, the {left} of {name} or the {right} of {name}?"
                out = session.answer(q)
                totals["n"] += 1
                totals["emitted"] += out["answer"] is not None
                totals["exact"] += out["answer"]==target
        broken = f"Who was born earlier, the director of {name} or the composer of {name} ZQXmissing?"
        totals["guessed_when_missing"] += session.answer(broken)["answer"] is not None
        if totals["titles"]>=limit:
            break
    return totals


if __name__=="__main__":
    root = Path("train/runs")
    torch.set_num_threads(2)
    with Session(root/"private/staged.pt",device="cuda",library=root/"library",adaptive=True) as s:
        print(json.dumps(check(s)),flush=True)
        print(json.dumps(s.answer("Who was born earlier, the director of Inception or the composer of Inception?")))
