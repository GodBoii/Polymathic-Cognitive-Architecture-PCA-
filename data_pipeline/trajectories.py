"""Build causal next-action targets from numeric task fingerprints and ordered events."""
import json
import random

import torch

from model_core.multitask import ACTIONS,BEGIN,FAILED


def split_rows(rows):
    groups = sorted({row[0] for row in rows})
    random.Random(640).shuffle(groups)
    held = set(groups[:max(1,len(groups)//5)])
    test = [row for row in rows if row[0] in held]
    blocked = {tuple(row[1]) for row in test}
    train = [row for row in rows if row[0] not in held and tuple(row[1]) not in blocked]
    if not train or not test:
        raise ValueError("Need separate training and held-out conversations")
    return train,test


def encode(rows,width,device):
    x = torch.zeros(len(rows),width+1)
    topics = torch.zeros(len(rows),width)
    histories = torch.full((len(rows),65),BEGIN,dtype=torch.long)
    targets = torch.full_like(histories,-100)
    for i,(_,prompt,answer,events,question,truncated) in enumerate(rows):
        if len(events)>64 or question not in (0,1) or truncated not in (0,1):
            raise ValueError("Invalid trajectory metadata")
        if any(type(k)!=int or not 0<=k<width for k in prompt+answer):
            raise ValueError("Unrecognized feature")
        if any(type(k)!=int or not 0<=k<=FAILED for k in events):
            raise ValueError("Unrecognized event")
        x[i,prompt] = 1
        x[i,-1] = question
        topics[i,answer] = 1
        histories[i,1:len(events)+1] = torch.tensor(events,dtype=torch.long)
        for j,event in enumerate(events):
            # A failed command is observable context, never a target action.
            if event!=FAILED:
                targets[i,j] = event
        if not truncated:
            targets[i,len(events)] = ACTIONS.index("stop")
    return tuple(t.to(device) for t in (x,histories,targets,topics))


def load(folder,device):
    schema = json.loads((folder/"schema.json").read_text())
    rows = [json.loads(line) for line in (folder/"sequences.jsonl").read_text().splitlines()]
    if tuple(schema["actions"])!=ACTIONS[:-1]:
        raise ValueError("Tool label order changed")
    train,test = split_rows(rows)
    print(json.dumps(dict(turns=len(rows),groups=len(set(r[0] for r in rows)),
                          train=len(train),held=len(test),events=sum(len(r[3]) for r in rows),
                          failure_markers=sum(r[3].count(FAILED) for r in rows),
                          capped=sum(r[5] for r in rows))),flush=True)
    return schema,encode(train,len(schema["v"]),device),encode(test,len(schema["v"]),device)


def baseline(train):
    _,history,y,_ = train
    counts = torch.bincount((history[y!=-100]*len(ACTIONS)+y[y!=-100]),
                            minlength=(BEGIN+1)*len(ACTIONS)).view(BEGIN+1,-1)
    return counts.argmax(1)


@torch.no_grad()
def evaluate(model,train,test):
    x,history,y,_ = test
    reference = baseline(train)[history]
    predictions = []
    shuffled = []
    for group in torch.arange(len(x),device=x.device).split(64):
        predictions.append(model.actions(x[group],history[group])[0].argmax(-1))
        shuffled.append(model.actions(x.roll(1,0)[group],history[group])[0].argmax(-1))
    prediction = torch.cat(predictions)
    control = torch.cat(shuffled)
    output = {}
    for label,subset in [("all",y!=-100),("first",history==BEGIN),("recovery",history==FAILED),
                         ("switch",(history!=y)&(history!=BEGIN)&(history!=FAILED))]:
        mask = subset & (y!=-100)
        output[label] = dict(n=int(mask.sum()),baseline=int((reference.eq(y)&mask).sum()),
                             correct=int((prediction.eq(y)&mask).sum()),shuffled=int((control.eq(y)&mask).sum()))
    return output
