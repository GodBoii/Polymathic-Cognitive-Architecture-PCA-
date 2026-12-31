"""Fit question and evidence roles on weak labels. Learn alternative terms from answer contexts."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import random

import torch
from torch.nn import functional as F

from data_pipeline.knowledge import split
from data_pipeline.typed_facts import key
from model_core.claim_encoder import Encoder,FIELDS,WORDS,encode,padded,window
from model_core.library import open_index,terms


def translations(root):
    counts = defaultdict(Counter)
    freq = Counter()
    articles = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))["data"]
    for article in articles:
        if split(article["title"])!=0:
            continue
        for p in article["paragraphs"]:
            for qa in p["qas"]:
                q = set(terms(qa["question"]))
                a = qa["answers"][0]
                start = a["answer_start"]
                context = p["context"][max(0,start-88):start]+" "+p["context"][start+len(a["text"]):start+len(a["text"])+88]
                support = {w for w in terms(context) if w.isalpha() and len(w)>3}-q
                freq.update(support)
                for w in q:
                    counts[w].update(support)
    lexicon = {}
    for word,table in counts.items():
        scores = Counter({w:float(n/math.sqrt(freq[w])) for w,n in table.items() if n>=6})
        if scores:
            lexicon[word] = dict(sorted(scores.items(),key=lambda r:(-r[1],r[0]))[:6])
    return lexicon


def queries(root,part):
    data = json.loads((root/f"native/web-{part}.json").read_text(encoding="utf8"))
    db = open_index(root/"library/typed.sqlite")
    try:
        for q,answers,name in data:
            values = set(map(key,answers))
            matches = {k for k,v in db.execute("SELECT kind,object FROM facts WHERE key=?",(name,))
                       if key(v) in values}
            tag = FIELDS.index(matches.pop()) if len(matches)==1 else 0
            mask = [int(w in name.split()) for w in WORDS.findall(q.lower())]
            yield encode(q),tag,mask
    finally:
        db.close()


def fit(train,dev,question=False):
    net = Encoder().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    rng = random.Random(809)
    weights = torch.ones(len(FIELDS),device="cuda")
    if question:
        weights[0] = .035
    def tensor(rows):
        x,y,masks = zip(*rows)
        return padded(x,"cuda"),torch.tensor(y,device="cuda"),padded(masks,"cuda")
    check = tensor(dev)
    best = -1
    for epoch in range(9 if question else 5):
        net.train()
        rng.shuffle(train)
        for i in range(0,len(train),128):
            x,y,mask = tensor(train[i:i+128])
            logits,tags = net(x)
            loss = F.cross_entropy(logits,y,weight=weights)
            if question:
                valid = x.ne(0)
                loss += 2*F.binary_cross_entropy_with_logits(tags[valid],mask[valid].float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            x,y,mask = check
            logits,tags = net(x)
            pred = logits.argmax(1)
            aligned = ((tags>0).eq(mask.bool())|x.eq(0)).all(1)
            hits = int((pred.eq(y)&y.ne(0)).sum())
            score = hits+(int(aligned.sum()) if question else int((pred.eq(y)&y.eq(0)).sum()))
            if score>best:
                best = score
                state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                result = dict(epoch=epoch+1,correct=int(pred.eq(y).sum()),positive_hits=hits,
                              positives=int(y.ne(0).sum()),n=len(dev),mask=int(aligned.sum()) if question else None)
    print("selected",result,flush=True)
    return state


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(809)
    folder = root/"native"
    parts = [[],[],[]]
    for line in (folder/"clauses.jsonl").read_text(encoding="utf8").splitlines():
        part,_,text,a,b,role = json.loads(line)
        parts[part].append((window(text,a,b),FIELDS.index(role),[0]))
    print("clauses",list(map(len,parts)),flush=True)
    state = fit(*parts[:2])
    torch.save(state,folder/"clause_role.pt")
    model = Encoder.restore(folder/"clause_role.pt")
    with torch.no_grad():
        x,y,_ = zip(*parts[2])
        pred = model(padded(x,"cpu"))[0].argmax(1)
        print("held clauses",int(pred.eq(torch.tensor(y)).sum()),len(y),"majority",Counter(y).most_common(1))
    questions = [list(queries(root,p)) for p in ("fit","check")]
    print("questions",list(map(len,questions)),flush=True)
    torch.save(fit(*questions,question=True),folder/"question_role.pt")
    lex = translations(root)
    print("translation vocabulary",len(lex))
    torch.save(lex,folder/"translations.pt")


if __name__=="__main__":
    run(Path("train/runs"))
