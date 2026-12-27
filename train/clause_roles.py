"""Distant supervision from title-aligned DBpedia roles and Wikipedia openings."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import torch

from data_pipeline.place_memory import held
from data_pipeline.typed_facts import key
from model_core.clause_roles import contexts
from model_core.library import open_index
from model_core.predicate import classify,role
from train.predicate import fit


ROLES = {"director","writer","author","artist","producer","musicComposer","starring","creator"}


def mine(articles,db):
    leads = articles.execute("SELECT title,passage FROM docs WHERE lead=1")
    for title,text in leads:
        if not any(word in text.casefold() for word in ("directed","written","song","novel","produced",
                                                       "starring","composed","created by","screenplay")):
            continue
        matches = defaultdict(set)
        for a,k,b in db.execute("SELECT subject,kind,object FROM facts WHERE key=?",(key(title),)):
            if a==title and role(k) in ROLES:
                matches[key(b)].add(role(k))
        if not matches:
            continue
        rivals = set.union(*matches.values())
        for span,phrase in contexts(text):
            kinds = matches.get(key(text[slice(*span)]),set())
            if len(kinds)>1:
                continue
            label = next(iter(kinds),"unknown")
            yield title,phrase,label,rivals-{label}


def report(rows,model):
    labels = model["labels"]
    totals = Counter()
    for start in range(0,len(rows),256):
        group = rows[start:start+256]
        probs = classify([r[1] for r in group],model)
        for (_,_,gold,rivals),p in zip(group,probs):
            score,i = p.max(0)
            guess = labels[int(i)]
            totals["n"] += 1
            totals["positive"] += gold!="unknown"
            if gold!="unknown" and rivals:
                totals["competition"] += 1
                totals["beats_rivals"] += int(all(p[labels.index(gold)]>p[labels.index(k)] for k in rivals))
            if guess!="unknown" and score>=model["threshold"]:
                totals["accepted"] += 1
                totals["correct"] += guess==gold
    print(json.dumps(totals),flush=True)


def run(root):
    torch.manual_seed(106)
    torch.set_num_threads(2)
    db = open_index(root/"library/typed.sqlite")
    articles = open_index(root/"library/english.sqlite")
    try:
        rows = list(mine(articles,db))
    finally:
        articles.close()
        db.close()
    print(Counter(label for _,_,label,_ in rows),flush=True)
    train = [(q,k,rivals,1.) for title,q,k,rivals in rows if not held(title)]
    test = [row for row in rows if held(row[0])]
    model = fit(train,seeds={k:[] for k in sorted(ROLES|{"unknown"})})
    model["threshold"] = .8
    report(test,model)
    torch.save(model,root/"private/clauses.pt")


if __name__=="__main__":
    run(Path("train/runs"))
