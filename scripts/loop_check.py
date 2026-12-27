"""Check fixed and adaptive middle loops and verify endpoints against independently joined rows."""
from collections import Counter
import json
from pathlib import Path
import sqlite3

import torch

from data_pipeline.loop_questions import dataset,encode,programs,LABELS
from model_core.inference import Session
from model_core.loop_query import decode


@torch.inference_mode()
def adaptive(session):
    reader = session.loop
    counts = Counter()
    for q,expected in dataset(programs()[2],453,48).items():
        tokens = encode(q)[None].to(reader.device)
        trace = reader.reader(reader.blocks,tokens,reader.mode,reader.depth,True)
        counts["examples"] += 1
        counts["passes"] += len(trace)
        counts["early"] += len(trace)<reader.depth
        counts["exact"] += decode(trace[-1][0])==tuple(LABELS[i] for i in expected if i)
    return counts


def grounded(session,folder,limit=100):
    db = sqlite3.connect((folder/"typed.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        db.execute("ATTACH DATABASE ? AS dates",((folder/"dates_index.sqlite").resolve().as_uri()+"?mode=ro",))
        db.execute("PRAGMA query_only=ON")
        # Reference values come from exact joins. Do not remove ambiguous results.
        result = Counter()
        for hop in (2,3):
            middle = ("JOIN facts m ON m.key=lower(a.object) AND m.subject=a.object AND m.kind='spouse'"
                      if hop==3 else "")
            person = "m.object" if hop==3 else "a.object"
            sql = f"""SELECT a.subject,b.object FROM facts a {middle}
                      JOIN dates.facts b ON b.key=lower({person}) AND b.subject={person}
                      AND b.kind='birthName'
                      WHERE a.kind='director' AND a.key=lower(a.subject)
                      ORDER BY a.rowid"""
            seen = set()
            for name,truth in db.execute(sql):
                if name in seen:
                    continue
                seen.add(name)
                q = "What is the birth name of the "+("spouse of the " if hop==3 else "")+"director of "+name+"?"
                answer = session.loop.plan(session.typed,q,adaptive=True)
                value = answer.render()["answer"] if answer else None
                result[f"{hop}_n"] += 1
                result[f"{hop}_emitted"] += value is not None
                result[f"{hop}_exact"] += value==truth
                if len(seen)==limit:
                    break
        return result
    finally:
        db.close()


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    with Session(root/"private/loop.pt",device="cuda",library=root/"library") as session:
        print(json.dumps(adaptive(session)),flush=True)
        print(json.dumps(grounded(session,root/"library")),flush=True)
