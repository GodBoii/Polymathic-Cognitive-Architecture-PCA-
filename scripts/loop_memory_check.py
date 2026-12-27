"""Audit year recall, cross-snapshot disagreements and untouched parent weights."""
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.inference import Session
from model_core.linked_dates import parse_birth
from data_pipeline.typed_facts import key


@torch.inference_mode()
def audit(session):
    stats = Counter()
    loop = session.loop
    for name in loop.ids:
        birth,death = loop.recall(name)
        facts = loop.dates.execute("SELECT kind,object FROM facts WHERE key=? AND subject=?",(key(name),name))
        pair = dict(facts)
        stats["entities"] += 1
        stats["recalled"] += (birth==int(pair["birthDate"][:4]))+(death==int(pair["deathDate"][:4]))
        for body, in session.english.execute("SELECT passage FROM docs WHERE title=? COLLATE NOCASE AND lead=1",(name,)):
            record = parse_birth(body)
            if record:
                stats["other_births"] += 1
                stats["agree"] += int(record[0].year==birth)
    return stats


if __name__=="__main__":
    root = Path("train/runs")
    folder = root/"private"
    torch.set_num_threads(2)
    with Session(folder/"loop.pt",library=root/"library") as s:
        parent = torch.load(folder/"verified_choice.pt",map_location="cpu",weights_only=True,mmap=True)
        if any(not torch.equal(parent["model"][k],v) for k,v in s.model.state_dict().items()):
            raise ValueError("Parent weights changed")
        print(json.dumps(audit(s)))
