"""Learn to align simple and English leads against same-name competitors."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.entity_link import link,signature,similarity
from model_core.library import open_index


def groups(simple,english):
    by_name = defaultdict(list)
    for title,idx in english.execute("SELECT title,id FROM docs WHERE lead=1"):
        by_name[key(title)].append((title,idx))
    for title,text in simple.execute("SELECT title,passage FROM docs WHERE lead=1"):
        base = key(title)
        options = by_name.get(base,[])
        if base and 2<=len(options)<=12:
            yield base,title,text,[(name,english.execute("SELECT passage FROM docs WHERE id=?",
                                   (idx,)).fetchone()[0]) for name,idx in options]


def fit(rows):
    x,y = [],[]
    for base,title,text,options in rows:
        anchor = signature(base,text)
        for name,body in options:
            x.append(similarity(anchor,signature(base,body)))
            y.append(float(name==title))
    x,y = torch.tensor(x),torch.tensor(y)
    if not 0<y.sum()<len(y):
        raise ValueError("Expected matches and same-name alternatives")
    head = torch.nn.Linear(x.shape[1],1)
    opt = torch.optim.AdamW(head.parameters(),lr=.06)
    for _ in range(300):
        cost = F.binary_cross_entropy_with_logits(head(x).flatten(),y)
        opt.zero_grad()
        cost.backward()
        opt.step()
    print(json.dumps(dict(pairs=len(y),positive=int(y.sum()))))
    return dict(coef=head.weight.detach()[0],bias=head.bias.item(),minimum=.8,margin=.2)


def evaluate(rows,model):
    counts = Counter()
    for base,title,text,options in rows:
        found = link(base,text,options,model)
        absent = [(n,b) for n,b in options if n!=title]
        counts["groups"] += 1
        counts["present"] += len(absent)<len(options)
        counts["chosen"] += found is not None
        counts["correct"] += found==title
        counts["false_when_removed"] += link(base,text,absent,model) is not None
    return counts


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(41)
    root = Path("train/runs")
    simple = open_index(root/"library/encyclopedia.sqlite")
    english = open_index(root/"library/english.sqlite")
    try:
        rows = list(groups(simple,english))
    finally:
        simple.close()
        english.close()
    model = fit(r for r in rows if not held(r[0]))
    print(json.dumps(evaluate((r for r in rows if held(r[0])),model)))
    torch.save(model,root/"private/linker.pt")
