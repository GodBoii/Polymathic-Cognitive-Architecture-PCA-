"""Controlled evidence interventions on real work credits and biography records."""
from collections import defaultdict
from datetime import date,timedelta
import json
from pathlib import Path
import random

import torch
from torch import nn

from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.diagnosis import Cause,Claim,observations
from model_core.library import open_index


def interventions(subject,kind,value,other,alternative,exclusive):
    # Synthetic changes stay in memory and never enter the evidence databases.
    unrelated = Claim(subject,"other",other,"A")
    single = Claim(subject,kind,value,"A")
    duplicate = Claim(subject,kind,value,"B")
    rival = Claim(subject+" (namesake)",kind,alternative,"B")
    yield [unrelated],kind,other,Cause.MISSING
    yield [],kind,None,Cause.MISSING
    for records in ([single,unrelated],[single,duplicate],[unrelated,duplicate,single]):
        yield records,kind,value,Cause.SUPPORTED
        yield records,kind,other,Cause.REASONING
        yield records,kind,None,Cause.MISSING
    for draft in (value,None,other):
        yield [single,rival,unrelated],kind,draft,Cause.AMBIGUOUS
        disputed = Claim(subject,kind,alternative,"B")
        yield [single,disputed],kind,draft,Cause.CONFLICT if exclusive else Cause.AMBIGUOUS


def examples(db,dates):
    for name,birth,death,_ in dates:
        changed = (date.fromisoformat(birth)+timedelta(days=366)).isoformat()
        for case in interventions(name,"birthDate",birth,death,changed,True):
            yield held(key(name)),case
    credits = defaultdict(dict)
    for name,kind,value in db.execute("SELECT subject,kind,object FROM facts WHERE kind IN ('director','musicComposer','producer') LIMIT 90000"):
        credits[name].setdefault(kind,set()).add(value)
    for name,records in credits.items():
        if not all(len(records.get(k,()))==1 for k in ("director","musicComposer","producer")):
            continue
        values = [next(iter(records[k])) for k in ("director","musicComposer","producer")]
        if len(set(values))==3:
            for case in interventions(name,"director",*values,False):
                yield held(key(name)),case


def train(root):
    torch.manual_seed(804)
    torch.set_num_threads(2)
    dates = torch.load(root/"library/dates.pt",map_location="cpu",weights_only=True)["rows"]
    db = open_index(root/"library/typed.sqlite")
    labels = [k.value for k in Cause]
    splits = [[],[]]
    rng = random.Random(804)
    try:
        for test,(claims,relation,draft,label) in examples(db,dates):
            # Vary source count, unrelated relations and whether a wrong draft occurs in the text.
            claims = list(claims)
            if claims:
                subject = claims[0].subject
                if rng.random()<.5:
                    claims = [c for c in claims if c.relation==relation]
                for i in range(rng.randrange(5)):
                    claims.append(Claim(subject,"unrelated",f"alternative {i}","D"))
                if claims and rng.random()<.5:
                    c = rng.choice(claims)
                    claims.append(Claim(c.subject,c.relation,c.value,"extra"))
            if label==Cause.REASONING and rng.random()<.5:
                draft = "unmentioned candidate"
            splits[test].append((observations(claims,relation,draft),labels.index(label.value)))
    finally:
        db.close()
    def tensors(rows):
        features,targets = zip(*rows)
        return torch.tensor(features,dtype=torch.float32),torch.tensor(targets)
    x,y = tensors(splits[0])
    model = nn.Sequential(nn.Linear(x.shape[1],24),nn.ReLU(),nn.Linear(24,len(labels)))
    opt = torch.optim.AdamW(model.parameters(),lr=.025)
    for _ in range(500):
        ix = torch.randint(len(x),(512,))
        loss = nn.functional.cross_entropy(model(x[ix]),y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    a,b = tensors(splits[1])
    pred = model(a).argmax(1)
    print(json.dumps(dict(train=len(x),test=len(a),correct=int(pred.eq(b).sum()),
          matrix=torch.bincount(b*5+pred,minlength=25).reshape(5,5).tolist(),labels=labels)))
    state = dict(labels=labels,hidden=model[0].weight.detach(),offset=model[0].bias.detach(),
                 out=model[2].weight.detach(),bias=model[2].bias.detach())
    torch.save(state,root/"private/diagnosis.pt")


if __name__=="__main__":
    train(Path("train/runs"))
