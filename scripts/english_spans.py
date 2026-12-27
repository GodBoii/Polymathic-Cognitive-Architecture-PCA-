"""Cache answer alternatives from the extra articles for controlled split comparisons."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from model_core.inference import Session
from model_core.library import open_index,retrieve
from model_core.researcher import read,usable
from scripts.knowledge_audit import questions


def generate(session,db,rows,*,candidates=None):
    outputs = [[] for _ in rows]
    pending = []
    for i,(question,_) in enumerate(rows):
        docs = usable(question,retrieve(db,question)) if candidates is None else candidates[i]
        for doc in docs:
            pending.append((i,(question,doc)))
    print("Passages",len(pending),flush=True)
    pending.sort(key=lambda pair:len(pair[1][1]["context"]))
    for i in range(0,len(pending),24):
        chunk = pending[i:i+24]
        groups = read(session,[item for _,item in chunk],depth=5)
        for (index,_),group in zip(chunk,groups,strict=True):
            outputs[index].extend(group)
    return [(q,a,v) for (q,a),v in zip(rows,outputs,strict=True)]


def report(rows):
    print(json.dumps(dict(n=len(rows),passages=sum(bool(v) for _,_,v in rows),
          substring=sum(any(normalize(a) in normalize(t["doc"]["context"]) for t in v) for _,a,v in rows),
          exact_candidate=sum(any(t["answer"]==a for t in v) for _,a,v in rows))),flush=True)


def run(root,include_simple=False):
    torch.set_num_threads(2)
    db = open_index(root/"library/english.sqlite")
    try:
        with Session(root/"private/discovery.pt",device="cuda") as session:
            for part in (1,2,0):
                if include_simple:
                    from train.evidence_rank import predict
                    base = predict(session,root,part,depth=5)
                    target = root/f"private/spans{part}.pt"
                    torch.save(base,target.with_suffix(".tmp"))
                    target.with_suffix(".tmp").replace(target)
                rows = list(questions(root,session.sp,part))[:1600]
                result = generate(session,db,rows)
                report(result)
                path = root/f"private/english{part}.pt"
                torch.save(result,path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
    finally:
        db.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-simple",action="store_true")
    run(Path("train/runs"),parser.parse_args().include_simple)
