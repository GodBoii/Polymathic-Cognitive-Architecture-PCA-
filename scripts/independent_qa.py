"""Compare two checkpoints on the same previously unused SQuAD development articles."""
import json
from pathlib import Path
import random

import torch

from data_pipeline.omni_fetch import fetch
from model_core.inference import Session
from model_core.reader import words
from model_core.reasoning import conflict,supports_relation
from model_core.workspace import decision
from train.joint import prepare


def sample(root,second=False,fresh=False):
    path = fetch("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
                 root/"joint/dev-v1.1.json","95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9")
    seen = set()
    for article in json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))["data"]:
        for p in article["paragraphs"]:
            seen.add(p["context"])
            seen.update(q["question"] for q in p["qas"])
    rows = []
    for article in json.loads(path.read_text(encoding="utf8"))["data"]:
        for p in article["paragraphs"]:
            if p["context"] in seen or len(words(p["context"]))>512:
                continue
            for q in p["qas"]:
                if q["question"] not in seen and len(words(q["question"]))<=32:
                    rows.append((p["context"],q["question"],{a["text"] for a in q["answers"]}))
    chosen = random.Random(719).sample(rows,1024)
    if second or fresh:
        used = {q for _,q,_ in chosen}
        other = random.Random(113).sample([r for r in rows if r[1] not in used],1024)
        if fresh:
            used.update(q for _,q,_ in other)
            passages = {p for p,_,_ in chosen+other}
            return random.Random(680).sample([r for r in rows if r[1] not in used and r[0] not in passages],1024)
        return other
    return chosen


@torch.inference_mode()
def evaluate(session,rows):
    totals = dict(n=len(rows),present=0,ranked=0,accepted=0,exact=0)
    flags = []
    for i in range(0,len(rows),32):
        chunk = rows[i:i+32]
        x,q,p,_,_ = prepare([(text,question,None) for text,question,_ in chunk],session.sp,session.device)
        trace,indices = session.model(x,q,p,texts=[(text,question) for text,question,_ in chunk])
        valid = trace[-1][0].gt(-1000).tolist()
        if hasattr(session.model,"contrast"):
            from model_core.contrast import adjust_batch
            trace = adjust_batch(trace,session.model.contrast,session.contrast_scale,
                                 [(text,q) for text,q,_ in chunk],indices)
        winner,confidence = decision(trace,session.power)
        for (text,question,answers),pairs,w,score,mask in zip(
                chunk,indices.tolist(),winner.tolist(),confidence.tolist(),valid):
            tokens = words(text)
            spans = [(tokens[a].start(),tokens[b].end()) for (a,b),ok in zip(pairs,mask) if ok]
            totals["present"] += any(text[a:b] in answers for a,b in spans)
            start,end = pairs[w]
            bounds = tokens[start].start(),tokens[end].end()
            hit = text[slice(*bounds)] in answers
            totals["ranked"] += hit
            emit = (score>=session.model.threshold.item() and not conflict(question,text)
                    and supports_relation(question,text,bounds)
                    and any(t.group().isalnum() for t in tokens[start:end+1]))
            totals["accepted"] += emit
            totals["exact"] += hit and emit
            flags.append(hit and emit)
    return totals,flags


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    for second in (False,True):
        rows = sample(root,second)
        results,flags = {},[]
        for name,file in [("integrated","pca.pt"),("joint","selected.pt")]:
            with Session(root/name/file,device="cuda") as session:
                results[name],hits = evaluate(session,rows)
                flags.append(hits)
            del session
        results["gained"] = sum(b and not a for a,b in zip(*flags))
        results["lost"] = sum(a and not b for a,b in zip(*flags))
        print(json.dumps(results),flush=True)
