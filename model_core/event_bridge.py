"""Controlled event experiment. Bind shared entities and years without using their names."""
from collections import Counter
import re

import torch

from data_pipeline.meaning_pairs import encode
from model_core.meaning_qa import restore
from model_core.semantic_loop import Meaning
from train.semantic_loop import support


def bind(claim,body):
    # This experiment assumes single-token proper names. Numbered slots follow claim order.
    text = claim+" "+body
    names = {}
    for w in re.findall(r"\b[A-Z][a-z]+\b",text):
        if w not in {"In","From","Between","On","During","At","By","After","Before","When","The","According"}:
            names.setdefault(w,"actor"+str(len(names)))
    years = {y:"time"+str(i) for i,y in enumerate(sorted(set(re.findall(r"\b\d{4}\b",text))))}
    mapping = dict(names,**years)
    def substitute(sentence):
        return re.sub(r"\b\w+\b",lambda m:mapping.get(m[0],m[0]),sentence)
    return substitute(claim),substitute(body)


def restore_event(folder,device,name="events.pt"):
    net = Meaning(grammar=name in ("grammar.pt", "grammar5m.pt"))
    if name == "grammar5m.pt":
        from model_core.expansion import GRAMMAR, expand
        expand(net, GRAMMAR)
    net.load_state_dict(torch.load(folder/name,map_location="cpu",weights_only=True))
    return net.eval().to(device)


@torch.no_grad()
def evaluate(folder,rows):
    import json
    threshold = json.loads((folder/"frozen.json").read_text())["nli"]
    networks = [("original",restore(folder,"cuda")),("adapted",restore_event(folder,"cuda"))]
    if (folder/"varied.pt").exists():
        networks.append(("varied",restore_event(folder,"cuda","varied.pt")))
    for name,net in networks:
        pairs = [(q,s) for _,q,p,n in rows for s in (p,n)]
        if name!="original":
            pairs = [bind(q,s) for q,s in pairs]
        x = torch.tensor([encode(q,s) for q,s in pairs],device="cuda")
        values = torch.cat([support(*net(batch)) for batch in x.split(192)]).reshape(-1,2).tolist()
        counts = Counter()
        for (kind,*_),(a,b) in zip(rows,values,strict=True):
            counts[kind+"_ordered"] += a>b
            counts[kind+"_both"] += a>=threshold>b
        print(name,dict(counts),flush=True)
