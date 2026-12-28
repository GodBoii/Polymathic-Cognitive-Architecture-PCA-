"""Run fresh, passage-free questions from articles absent from the first transfer sample."""
from pathlib import Path
import json
import random

import torch

from model_core.native_reader import Native
from model_core.native_paths import Facts
from model_core.native_votes import restore,choose
from model_core.native_policy import route
from scripts.native_qa import audit
from train.native_policy import load


def sample(root):
    data = json.loads((root/"joint/dev-v1.1.json").read_text(encoding="utf8"))["data"]
    previous = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))
    exclude = {a["title"] for a in previous["data"]}
    seen = {q for q,_,_ in load(root/"native","transfer")}
    pool = []
    for article in data:
        questions = [qa for p in article["paragraphs"] for qa in p["qas"]]
        if article["title"] in exclude or any(qa["question"] in seen for qa in questions):
            continue
        pool.extend((qa["question"],sorted({v["text"] for v in qa["answers"]}))
                    for qa in questions if len(qa["question"].split())<25)
    print("eligible",len(pool),flush=True)
    return random.Random(9101).sample(pool,min(96,len(pool)))


def run(root):
    torch.set_num_threads(2)
    folder = root/"native"
    model = Native(root,"cuda")
    facts = Facts(root)
    try:
        rows = sample(root)
        if not rows:
            raise ValueError("No unseen articles")
        data = [(q,a,model.trace(q)) for q,a in rows]
        net,narrow = restore(folder)
        wide = json.loads((folder/"budget.json").read_text())["threshold"]
        for threshold in (narrow,wide):
            print(threshold,json.dumps(audit(data,facts,(net,threshold))),flush=True)
        for part in ("test","transfer"):
            checked = 0
            for q,_,trace in load(folder,part):
                if route(q,facts) is not None:
                    continue
                prediction = choose(trace,net,wide)
                if prediction["answer"] is None:
                    continue
                start,end = prediction["article_span"]
                urls = {d["doc"] for d in trace["docs"] if d["source"]==prediction["source"]}
                if not any(model.sections.article(i)[1][start:end]==prediction["answer"] for i in urls):
                    raise ValueError("Invalid archived source")
                checked += 1
            print(part,"verified offsets",checked,flush=True)
    finally:
        facts.close()
        model.close()


if __name__=="__main__":
    run(Path("train/runs"))
