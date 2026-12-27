"""Probe predicate switches on held article titles with multiple credited people."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.clause_roles import from_lead
from model_core.inference import Session
from model_core.predicate import lookup,role


def check(session,limit=500):
    counts = Counter()
    for (title,) in session.english.execute("SELECT title FROM docs WHERE lead=1 AND passage LIKE '%directed by%' ORDER BY id"):
        if not held(title) or "(" in title:
            continue
        rows = session.typed.execute("SELECT kind,object FROM facts WHERE key=? AND subject=?",
                                     (key(title),title)).fetchall()
        targets = [{obj for k,obj in rows if role(k)==kind} for kind in ("director","musicComposer")]
        if any(len(group)!=1 for group in targets) or targets[0]==targets[1]:
            continue
        counts["titles"] += 1
        paired = True
        for prefix,expected in zip(("Who directed ","Who composed the music for "),targets):
            question = prefix+title+"?"
            typed = lookup(session.typed,question,session.competition["predicate"])
            prose = from_lead(session.english,question,session.competition)
            for name,verdict in (("typed",typed),("article",prose)):
                value = verdict.render()["answer"] if verdict else None
                counts[name+"_emitted"] += value is not None
                counts[name+"_correct"] += value in expected
                if name=="typed":
                    paired &= value in expected
        counts["both_typed"] += paired
        if counts["titles"]==limit:
            break
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    with Session(root/"private/relations.pt",library=root/"library") as s:
        print(json.dumps(check(s)))
