"""Evaluate complete passage decisions on held credits, missing roles and incompatible dates."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.inference import Session
from model_core.library import open_index


def cases(db,limit=100,offset=0):
    titles = db.execute("SELECT subject,object FROM facts WHERE kind='director' ORDER BY rowid")
    seen = set()
    for name,director in titles:
        if not held(key(name)) or name in seen or "(" in name or "." in name+director:
            continue
        people = db.execute("SELECT kind,object FROM facts WHERE key=? AND subject=?",
                            (key(name),name)).fetchall()
        composers = {b for k,b in people if k=="musicComposer"}
        if len(composers)!=1 or sum(k=="director" for k,b in people)!=1:
            continue
        other = composers.pop()
        if other==director or "." in other:
            continue
        seen.add(name)
        if len(seen)<=offset:
            continue
        q = f"Who directed {name}?"
        credit = f"{name} was directed by {director}."
        distractor = f"{name} was scored by {other}."
        yield "credit",q,distractor+" "+credit,director
        yield "missing",q,distractor,None
        yield "ambiguous",q,f"{name} (original) was directed by {director}. {name} (remake) was directed by {other}.",None
        # Synthetic dates are never ingested as knowledge.
        yield "conflict",f"What year was {director} born?",f"{director} was born in 1900. {director} was born in 1902.",None
        if len(seen)==limit+offset:
            return


def chronology_cases():
    for i in range(80):
        a,b = (1983,1964) if i%2 else (1964,1983)
        text = f"Ari was born in {a+i//4}. Pat was born in {b+i//4}."
        direction = "later" if i%4<2 else "earlier"
        target = "Ari" if (a>b)==(direction=="later") else "Pat"
        yield "comparison",f"Who was born {direction}, Ari or Pat?",text,target


def score(session,rows):
    report = defaultdict(Counter)
    def clean(value):
        return normalize(value).rstrip(".") if value else None
    for kind,q,text,expected in rows:
        result = session.answer(q,text)
        a = clean(result.get("initial_answer",result["answer"]))
        b = clean(result["answer"])
        truth = clean(expected)
        counts = report[kind]
        counts["n"] += 1
        counts["first_correct"] += a==truth
        counts["final_correct"] += b==truth
        counts["repaired"] += a!=truth and b==truth
        counts["damaged"] += a==truth and b!=truth
        counts[result.get("diagnosis","unreviewed")] += 1
    return report


if __name__=="__main__":
    root = Path("train/runs")
    torch.set_num_threads(2)
    db = open_index(root/"library/typed.sqlite")
    try:
        with Session(root/"private/review.pt",device="cuda") as s:
            print(json.dumps(score(s,chronology_cases())),flush=True)
            for offset in (0,100):
                print(json.dumps(dict(offset=offset,counts=score(s,cases(db,offset=offset)))),flush=True)
    finally:
        db.close()
