"""Learn question to predicate alignment from train-only matches and explicit role cues."""
from collections import Counter
import json
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn import functional as F

from data_pipeline.typed_facts import key
from model_core.library import open_index
from model_core.predicate import cues,encode,lookup,mentions,role
from scripts.knowledge_audit import questions


SEEDS = {
    "author":["who wrote entity","who wrote the book entity","who is the author of entity","who wrote the novel entity"],
    "writer":["who wrote the film entity","who wrote the song entity","who wrote the screenplay for entity"],
    "director":["who directed entity","who is the director of entity","who directed the movie entity"],
    "artist":["who sings the song entity","who sings entity","who sang the song entity","who recorded entity","who performs entity"],
    "producer":["who produced entity","who is the producer of entity"],
    "musicComposer":["who composed the music for entity","who scored entity"],
    "publisher":["who published entity","who is the publisher of entity"],
    "developer":["who developed entity","who developed the game entity"],
    "creator":["who created entity","who is the creator of entity"],
    "birthPlace":["where was entity born","what is the birthplace of entity"],
    "deathPlace":["where did entity die","where did entity pass away"],
    "capital":["what is the capital of entity","what is the capital city of entity"],
    "currency":["what currency is used in entity","what is the currency of entity"],
    "country":["which country is entity in","what country is entity located in"],
    "spouse":["who was entity married to","who married entity"],
    "unknown":["who played a character in entity","when did entity come out","what year was entity released",
               "who was not in entity","who is the current owner of entity","where was entity filmed"]
}


def examples(db,rows):
    for q,a in rows:
        for masked,facts in mentions(db,q):
            matched = {role(k) for _,k,obj in facts if key(obj)==key(a)}
            if len(matched)>1 or not matched.issubset(SEEDS):
                continue
            kind = matched.pop() if len(matched)==1 else "unknown"
            competitors = {role(k) for _,k,_ in facts if role(k) in SEEDS and role(k)!=kind}
            yield masked,kind,competitors,1. if kind!="unknown" else .012


def fit(rows,seeds=SEEDS):
    labels = sorted(seeds)
    for k,patterns in seeds.items():
        rows.extend((p,k,set(labels)-{k},6.) for p in patterns)
    counts = Counter(t for q,_,_,_ in rows for t in cues(q))
    kept = {w for w,n in counts.items() if n>=5}
    for patterns in seeds.values():
        for p in patterns:
            kept.update(cues(p))
    vocab = {w:i for i,w in enumerate(sorted(kept))}
    x = torch.cat([encode([q for q,*_ in rows[i:i+512]],vocab).to_sparse()
                   for i in range(0,len(rows),512)]).coalesce().cuda()
    target = torch.tensor([labels.index(k) for _,k,_,_ in rows],device="cuda")
    weight = torch.tensor([w for *_,w in rows],device="cuda")
    rivals = torch.tensor([[k in alternatives for k in labels] for _,_,alternatives,_ in rows],device="cuda")
    # Sparse full-batch features. Keep gradients dense only for the small weight matrix.
    head = torch.nn.Linear(len(vocab),len(labels),device="cuda")
    opt = torch.optim.AdamW(head.parameters(),lr=.05)
    for _ in range(120):
        logits = torch.sparse.mm(x,head.weight.T)+head.bias
        gold = logits.gather(1,target[:,None])
        hard = (logits-gold+1.).masked_fill(~rivals,-100).amax(1).relu()
        cost = F.cross_entropy(logits,target,reduction="none")+.4*hard
        loss = (cost*weight).sum()/weight.sum()+.0001*head.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    context = sorted({w for patterns in seeds.values() for p in patterns for w in p.split()})
    return dict(labels=labels,context=context,vocab=vocab,weights=head.weight.detach().cpu(),
                bias=head.bias.detach().cpu(),threshold=.6)


def evaluate(db,model,rows):
    results = [lookup(db,q,model) for q,_ in rows]
    print(json.dumps(dict(n=len(rows),emitted=sum(bool(r and r.bounds) for r in results),
                     conflicts=sum(bool(r and not r.bounds) for r in results),
                     correct=sum(bool(r and r.render()["answer"]==a)
                                 for r,(_,a) in zip(results,rows)))),flush=True)


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(100)
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    db = open_index(root/"library/typed.sqlite")
    try:
        rows = list(examples(db,questions(root,sp,0)))
        print(Counter(k for _,k,_,_ in rows),flush=True)
        model = fit(rows)
        torch.save(model,root/"private/predicate.pt")
        for part in (1,2):
            evaluate(db,model,list(questions(root,sp,part)))
    finally:
        db.close()


if __name__=="__main__":
    run(Path("train/runs"))
