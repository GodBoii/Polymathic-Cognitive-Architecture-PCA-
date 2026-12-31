"""Test paired semantic changes outside the generated training grammar."""
from collections import Counter
from pathlib import Path
import random

import torch

from data_pipeline.meaning_pairs import encode
from model_core.meaning_qa import restore
from train.semantic_loop import support


def challenges():
    rng = random.Random(7135)
    for _ in range(128):
        a,b,c = rng.sample("Rio Noa Dev Mei Bo Kit Liv Cam Sol Ren Gia Pia".split(),3)
        y = rng.randrange(1900,1999)
        z = y+rng.randrange(2,17)
        yield "direction",f"{b} was thanked by {a}.",f"{a} thanked {b} at noon.",f"{b} thanked {a} at noon."
        yield "irrelevant",f"{a} assisted {b}.",f"{c} met {b} after {a} assisted {b}.",f"{c} assisted {b} after {a} met {b}."
        yield "temporal",f"{a} joined earlier than {b}.",f"In {y} {a} joined. In {z} {b} joined.",f"In {z} {a} joined. In {y} {b} joined."
        yield "scope",f"{a} held office in {y+1}.",f"{a} held office from {y} to {z}.",f"{a} held office from {z} to {z+3}."
        yield "cause",f"{a} triggered {b}.",f"{b} resulted from {a}.",f"{a} resulted from {b}."
        yield "sequence",f"{a} caused {b}.",f"{a} was responsible for {b}.",f"{a} happened just before {b}."
        yield "negation",f"{a} supported {b}.",f"{a} supported {b}, unlike {c}.",f"{a} did not support {b}, unlike {c}."


@torch.inference_mode()
def probe(net,threshold):
    rows = list(challenges())
    x = torch.tensor([encode(q,s) for _,q,p,n in rows for s in (p,n)],device=next(net.parameters()).device)
    for mode in ("carry","reset"):
        values = torch.cat([support(*net(t,reset=mode=="reset")) for t in x.split(192)]).view(-1,2).tolist()
        counts = Counter()
        for (kind,*_),(a,b) in zip(rows,values,strict=True):
            counts[kind+"_ordered"] += a>b
            counts[kind+"_both"] += a>=threshold>b
        print(mode,dict(counts))


if __name__=="__main__":
    import json
    folder = Path("train/runs/meaning")
    probe(restore(folder,"cuda"),json.loads((folder/"frozen.json").read_text())["nli"])
