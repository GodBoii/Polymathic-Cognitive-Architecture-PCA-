"""Learn a question-to-path ranker using held-out cue statistics per training fold."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline.natural_programs import load,tokens
from model_core.free_program import Ranker,cues,proposals
from model_core.library import open_index


def learn(rows):
    counts = defaultdict(Counter)
    totals = Counter()
    for _,_,words,path in rows:
        for k in path:
            counts[k].update(cues(words))
        totals.update(cues(words))
    return {k:{w:n/(totals[w]+1) for w,n in terms.items()} for k,terms in counts.items()}


def examples(db,rows,lexicons,phrases):
    for i,(q,title,words,path) in enumerate(rows):
        options = proposals(db,q,lexicons[i%len(lexicons)],phrases)
        if not options:
            continue
        x = torch.tensor([r[3] for r in options],dtype=torch.float32)
        gold = torch.tensor([tokens(r[0])==tokens(title) and r[1]==path for r in options])
        yield x,gold


def fit(data):
    net = Ranker(data[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.018)
    x = torch.cat([r[0] for r in data])
    y = torch.cat([r[1] for r in data])
    group = torch.repeat_interleave(torch.arange(len(data)),torch.tensor([len(r[0]) for r in data]))
    present = torch.tensor([r[1].any() for r in data])
    print(json.dumps(dict(groups=len(data),programs=len(y),available=int(present.sum()))),flush=True)
    for _ in range(250):
        logits = net(x)
        # Each question has its own null score, fixed at zero.
        mass = torch.ones(len(data)).scatter_add(0,group,logits.clamp(-20,20).exp())
        loss = ((mass.log()-torch.zeros_like(mass).scatter_add(0,group,logits*y))*(1+present.float())).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


def run(folder):
    torch.manual_seed(501)
    torch.set_num_threads(2)
    db = open_index(folder/"library/open_relations.sqlite")
    try:
        rows = list(load(folder/"library","train"))
        dev = rows[::5]
        train = [r for i,r in enumerate(rows) if i%5]
        folds = [learn([r for i,r in enumerate(train) if i%4!=fold]) for fold in range(4)]
        phrases = torch.load(folder/"private/phrases.pt",weights_only=True)
        net = fit(list(examples(db,train,folds,phrases)))
        lexicon = learn(train)
        scored = []
        with torch.no_grad():
            for x,gold in examples(db,dev,[lexicon],phrases):
                p = F.pad(net(x),(0,1)).softmax(0)[:-1]
                scored.append((float(p.max()),bool(gold[p.argmax()])))
        def utility(t):
            hits = [v for s,v in scored if s>=t]
            return 3*sum(hits)-len(hits),-len(hits)
        threshold = max([i/100 for i in range(35,100)],key=utility)
        print(json.dumps(dict(train=len(train),dev=len(dev),threshold=threshold,
                              accepted=sum(s>=threshold for s,_ in scored),
                              correct=sum(v for s,v in scored if s>=threshold))),flush=True)
        torch.save(dict(weights=net.state_dict(),lexicon=lexicon,threshold=threshold,phrases=phrases),
                   folder/"private/free_program.pt")
    finally:
        db.close()


if __name__=="__main__":
    run(Path("train/runs"))
