"""Acquire source-linked biographical facts and rehearse verified year targets locally."""
from datetime import date
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
from torch.nn import functional as F

from model_core.biography import biography
from model_core.library import open_index


def collect(db):
    records = []
    titles = db.execute("""SELECT title FROM docs WHERE lead=1 AND passage GLOB '*[0-9][0-9][0-9][0-9]*'
                           AND passage LIKE '%) was %' ORDER BY title""")
    for title, in titles:
        if "(" in title or not 2<=len(title.split())<=5 or not title[0].isupper():
            continue
        row = biography(db,title)
        if row is None:
            continue
        _,text,source,match,birth,death = row
        if not death or birth.year<1500 or death.year>2023 or death.year-birth.year>110:
            continue
        if not re.search(r"\b(actor|author|singer|politician|writer|scientist|painter|artist|musician|player|composer|poet|physicist|actress|director|president|mathematician|journalist|engineer|leader|historian|philosopher)\b",text[match.end():match.end()+100],re.I):
            continue
        records.append((title,birth.isoformat(),death.isoformat(),source))
    return records


class DateMemory(nn.Module):
    def __init__(self,count):
        super().__init__()
        self.entity = nn.Embedding(count,128)
        self.years = nn.Linear(128,2*524)

    def forward(self,entity):
        return self.years(self.entity(entity)).view(-1,2,524)


def train(folder):
    torch.manual_seed(109)
    torch.set_num_threads(2)
    db = open_index(folder/"encyclopedia.sqlite")
    try:
        rows = collect(db)
    finally:
        db.close()
    random.Random(109).shuffle(rows)
    device = "cuda"
    y = torch.tensor([[date.fromisoformat(d).year-1500 for d in row[1:3]] for row in rows],device=device)
    model = DateMemory(len(rows)).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.012)
    indices = torch.arange(len(rows),device=device)
    hard = indices[:0]
    for epoch in range(30):
        shuffled = torch.randperm(len(y),device=device)
        for ix in torch.cat((shuffled,hard)).split(512):
            logits = model(ix)
            loss = F.cross_entropy(logits.flatten(0,1),y[ix].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            matches = torch.cat([model(ix).argmax(-1) for ix in indices.split(512)])==y
            hard = indices[~matches.all(1)]
            print(json.dumps(dict(epoch=epoch+1,entities=len(rows),both_correct=int(matches.all(1).sum()),
                                  individual_correct=int(matches.sum()))),flush=True)
            if not len(hard):
                break
    torch.save(dict(rows=rows,weights=model.cpu().state_dict()),folder/"dates.tmp")
    (folder/"dates.tmp").replace(folder/"dates.pt")


if __name__=="__main__":
    train(Path("train/runs/library"))
