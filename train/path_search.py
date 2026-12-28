"""Train a separate graph proposal experiment. Test labels are only used for reporting."""
from pathlib import Path
from collections import Counter

import torch

from data_pipeline.natural_programs import load,tokens
from model_core.library import open_index
from model_core.path_search import Search, features
from train.free_program import fit,learn


def examples(search,rows,folds):
    for i,(q,title,_,path) in enumerate(rows):
        paths = search.paths(q)
        lex = folds[i%len(folds)]
        x = torch.tensor([features(w,p,lex) for (_,p),w in paths.items()],dtype=torch.float32)
        y = torch.tensor([tokens(t)==tokens(title) and p==path for t,p in paths],dtype=torch.bool)
        yield len(path),x,y


@torch.no_grad()
def measure(net,samples,threshold=None):
    guesses = []
    for depth,x,y in samples:
        if not len(y):
            guesses.append((depth,False,False,0.))
            continue
        prob = torch.nn.functional.pad(net(x),(0,1)).softmax(0)[:-1]
        guesses.append((depth,bool(y.any()),bool(y[prob.argmax()]),float(prob.max())))
    if threshold is None:
        threshold = max([i/100 for i in range(10,100)],key=lambda t:
                        sum(3*hit-1 for _,_,hit,p in guesses if p>=t))
    for k in (1,2):
        rows = [r for r in guesses if r[0]==k]
        print(k,len(rows),Counter(reachable=sum(r for _,r,_,_ in rows),
              top=sum(h for _,_,h,_ in rows),accepted=sum(p>=threshold for *_,p in rows),
              correct=sum(h and p>=threshold for _,_,h,p in rows)),threshold,flush=True)
    return threshold


def run(root):
    torch.manual_seed(501)
    torch.set_num_threads(2)
    db = open_index(root/"library/open_relations.sqlite")
    try:
        search = Search(db)
        rows = list(load(root/"library","train"))
        dev = rows[::5]
        train = [r for i,r in enumerate(rows) if i%5]
        folds = [learn([r for i,r in enumerate(train) if i%4!=fold]) for fold in range(4)]
        net = fit([(x,y) for _,x,y in examples(search,train,folds) if len(y)])
        lex = learn(train)
        threshold = measure(net,examples(search,dev,[lex]))
        torch.save(dict(weights=net.state_dict(),lexicon=lex,threshold=threshold),
                   root/"private/path_search.pt")
        measure(net,examples(search,load(root/"library","test"),[lex]),threshold)
    finally:
        db.close()


if __name__=="__main__":
    run(Path("train/runs"))
