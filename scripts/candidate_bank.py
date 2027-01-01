"""Cache predictions for previously excluded longer article QA and control splits."""
import json
from pathlib import Path
import random

import torch

from data_pipeline.knowledge import split
from data_pipeline.omni_fetch import checksum
from model_core.inference import Session
from model_core.reader import words
from scripts.independent_qa import sample
from train.joint import prepare
from train.workspace import examples


def extra(root,excluded):
    articles = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))["data"]
    rows = []
    for article in articles:
        if split(article["title"]):
            continue
        for para in article["paragraphs"]:
            text = para["context"]
            if len(words(text))>320:
                continue
            for qa in para["qas"]:
                q = qa["question"]
                key = " ".join(q.split()).casefold()
                if key in excluded or len(words(q))>32:
                    continue
                excluded.add(key)
                rows.append((text,q,[qa["answers"][0]["text"]]))
    random.Random(380).shuffle(rows)
    return rows[:16000]


@torch.inference_mode()
def cache(session,rows,path):
    with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
        for i in range(0,len(rows),48):
            chunk = rows[i:i+48]
            x,q,p,_,_ = prepare([(t,s,None) for t,s,_ in chunk],session.sp,"cuda")
            history,pairs = session.model(x,q,p,texts=[(t,s) for t,s,_ in chunk])
            scores,check,related = history[-1]
            for (text,question,answers),ix,rank,verify,relation in zip(
                    chunk,pairs.tolist(),scores.tolist(),check.tolist(),related.tolist()):
                refs = [answers] if isinstance(answers,str) else sorted(answers)
                print(json.dumps([text,question,refs,ix,rank,verify,relation]),file=out)
            if i%2400==0:
                print(path.name,i,len(rows),flush=True)
    path.with_suffix(".tmp").replace(path)


def build(root):
    folder = root/"contrast"
    folder.mkdir(exist_ok=True)
    parent = root/"joint/selected.pt"
    with Session(parent,device="cuda") as session:
        train,dev,test = examples(root,session.sp)
        excluded = {" ".join(q.split()).casefold() for rows in (train,dev,test) for _,q,_ in rows}
        more = extra(root,excluded)
        print("additional training",len(more),flush=True)
        cache(session,dev,folder/"dev.jsonl")
        cache(session,test,folder/"test.jsonl")
        cache(session,sample(root)+sample(root,True),folder/"external.jsonl")
        more.sort(key=lambda r:len(r[0]))
        cache(session,more,folder/"train.jsonl")
    (folder/"parent.sha256").write_text(checksum(parent))


if __name__=="__main__":
    torch.set_num_threads(2)
    build(Path("train/runs"))
