"""Extend date recall on unambiguous historical records outside the original calendar."""
from datetime import date
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_core.library import open_index
from train.date_memory import DateMemory


def collect(db,known,limit=24576):
    sql = """SELECT subject,
             max(CASE WHEN kind='birthDate' THEN object END),
             max(CASE WHEN kind='deathDate' THEN object END)
             FROM facts WHERE kind IN ('birthDate','deathDate')
             GROUP BY subject HAVING count(DISTINCT kind)=2 AND count(*)=2
             ORDER BY min(rowid)"""
    rows = []
    for name,birth,death in db.execute(sql):
        if name.casefold() in known or "(" in name:
            continue
        a,b = date.fromisoformat(birth),date.fromisoformat(death)
        if 1500<=a.year and a<b and b.year<=2017 and b.year-a.year<=115:
            rows.append((name,a.year-1500,b.year-1500))
            if len(rows)>=limit:
                break
    return rows


def run(root):
    torch.manual_seed(291)
    torch.set_num_threads(2)
    folder = root/"private"
    state = torch.load(folder/"verified_choice.pt",map_location="cpu",weights_only=True,mmap=True)
    known = {r[0].casefold() for r in state["dates"]}
    db = open_index(root/"library/dates_index.sqlite")
    try:
        rows = collect(db,known)
    finally:
        db.close()
    y = torch.tensor([r[1:] for r in rows],device="cuda")
    model = DateMemory(len(rows)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.013)
    ids = torch.arange(len(rows),device="cuda")
    hard = ids[:0]
    for epoch in range(25):
        for batch in torch.cat((torch.randperm(len(rows),device="cuda"),hard)).split(512):
            loss = F.cross_entropy(model(batch).flatten(0,1),y[batch].flatten())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            correct = torch.cat([model(chunk).argmax(-1) for chunk in ids.split(512)]).eq(y)
            hard = ids[~correct.all(1)]
            print(json.dumps(dict(epoch=epoch+1,entities=len(rows),correct=int(correct.sum()),
                                  total=y.numel())),flush=True)
            if not len(hard):
                break
    torch.save(dict(names=[r[0] for r in rows],weights=model.cpu().state_dict()),folder/"extra_years.pt")


if __name__=="__main__":
    run(Path("train/runs"))
