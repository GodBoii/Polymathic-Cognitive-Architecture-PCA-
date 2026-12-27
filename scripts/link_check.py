"""Check alternate names against Simple English year records and probe missing entities."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.omni_batches import Corpus
from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.biography import dated_fact
from model_core.inference import Session
from model_core.linked_dates import plan
from scripts.joint_check import retention
from train.multitask import date_check


def alias_check(session,limit=250):
    years = {name:b[:4] for name,b,_,_ in session.timeline.rows if held(key(name))}
    counts = Counter(prior_dates_attempts=0,prior_dates_correct=0)
    seen = set()
    rows = session.archive.aliases.execute("SELECT title,value FROM entries ORDER BY rowid")
    for alias,target in rows:
        if target not in years or target in seen or key(alias)==key(target):
            continue
        if not 2<=len(alias.split())<=5 or not alias.replace(" ","").isalpha():
            continue
        seen.add(target)
        q = "What year was "+alias+" born?"
        before = dated_fact(session.library,q)
        after = plan(session,q)
        counts["n"] += 1
        counts["conflicts"] += bool(after and "conflict" in after.reason)
        for label,result in (("prior_dates",before),("linked",after)):
            if result and result.bounds:
                counts[label+"_attempts"] += 1
                counts[label+"_correct"] += result.render()["answer"]==years[target]
        missing = plan(session,"What year was "+alias+" XQZunknown born?")
        counts["unknown_accepted"] += bool(missing and missing.bounds)
        if len(seen)==limit:
            break
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    with Session(root/"private/linked.pt",device="cuda",library=root/"library") as s:
        print(json.dumps(alias_check(s)),flush=True)
        years = torch.tensor([[int(r[1][:4])-1500,int(r[2][:4])-1500] for r in s.timeline.rows],device="cuda")
        print(json.dumps(date_check(s.model,years)),flush=True)
        print(json.dumps(retention(s,Corpus(root/"omni-data",[],count=10,replay=False))))
