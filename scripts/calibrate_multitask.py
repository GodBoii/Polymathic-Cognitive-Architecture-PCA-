"""Choose the private model's support threshold without using the reporting split."""
import json
import sqlite3
from pathlib import Path

import torch

from model_core.evidence_rank import evidence_features,choose_scored
from train.evidence_rank import predict


@torch.inference_mode()
def score_rows(session,rows):
    result = []
    for question,answer,items in rows:
        scores = []
        if items:
            ids = session.sp.encode("Question: "+question+"\nAnswer:",add_bos=True)
            prompt = torch.tensor([ids],device=session.device).expand(len(items),-1)
            scores = session.model.support_scores(prompt,evidence_features(question,items).to(session.device))
            scores = scores.sigmoid().tolist()
        result.append((question,answer,items,scores))
    return result


def metrics(rows,cutoff):
    correct = emitted = 0
    for question,answer,items,scores in rows:
        value = choose_scored(question,items,scores,cutoff).render()["answer"]
        correct += value==answer
        emitted += value is not None
    return dict(n=len(rows),correct=correct,emitted=emitted,cutoff=cutoff)


def calibrate(root):
    from model_core.inference import Session
    torch.set_num_threads(2)
    folder = root/"private"
    path = folder/"unified.pt"
    with Session(path,device="cuda") as session:
        dev = score_rows(session,predict(session,root,1))
        options = [metrics(dev,i/100) for i in range(101)]
        def utility(r):
            return 5*r["correct"]-r["emitted"],r["correct"]
        chosen = max(options,key=utility)
        print(json.dumps(dict(dev=chosen)),flush=True)
        test = score_rows(session,predict(session,root,2))
        print(json.dumps(dict(test=metrics(test,chosen["cutoff"]))),flush=True)
    state = torch.load(path,map_location="cpu",weights_only=True)
    state["library_threshold"] = chosen["cutoff"]
    graph = sqlite3.connect((root/"library/relations.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        state["edges"] = graph.execute("SELECT subject,kind,object,proof,url FROM edges").fetchall()
    finally:
        graph.close()
    torch.save(state,folder/"selected.tmp")
    (folder/"selected.tmp").replace(folder/"selected.pt")


if __name__=="__main__":
    calibrate(Path("train/runs"))
