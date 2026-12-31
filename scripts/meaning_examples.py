"""Small hand-written post-training probes. Do not use these examples for selection."""
import json
from pathlib import Path

import torch

from model_core.event_bridge import bind,restore_event
from model_core.meaning_qa import restore
from scripts.meaning_qa import check


PAIRS = [
    ("Eli helped Lara.", "Eli helped Lara.", "Lara helped Eli."),
    ("Nora employed Ravi.", "Ravi was employed by Nora.", "Nora was employed by Ravi."),
    ("Lena was the winner.", "Lena defeated Dara.", "Dara defeated Lena."),
    ("Amir taught in 1880.", "Amir taught from 1873 until 1897.", "Amir taught from 1885 until 1897."),
    ("Dana started before Rhea.", "Rhea started in 2005 and Dana in 1998.",
     "Dana started in 2005 and Rhea in 1998."),
    ("The outage caused the delay.", "The delay occurred because of the outage.",
     "The outage was reported shortly before the delay."),
    ("Mira wrote the report.", "Mira wrote the report that Emil edited.",
     "Mira edited the report that Emil wrote."),
    ("Rosa visited Rome.", "Rosa visited Rome, but Talia stayed home.",
     "Talia visited Rome, but Rosa stayed home."),
]


if __name__=="__main__":
    torch.set_num_threads(2)
    folder = Path("train/runs/meaning")
    cutoff = json.loads((folder/"frozen.json").read_text())["nli"]
    for mode,net in (("base",restore(folder,"cpu")),("varied",restore_event(folder,"cpu","varied.pt"))):
        scores = []
        for q,pos,neg in PAIRS:
            def value(s):
                claim,body = bind(q,s) if mode=="varied" else (q,s)
                return check(net,claim,body,cutoff)["support_score"]
            scores.append((value(pos),value(neg)))
        print(mode,sum(a>b for a,b in scores),sum(a>=cutoff>b for a,b in scores),
              [[round(a,3),round(b,3)] for a,b in scores])
