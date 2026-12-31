"""Native semantic training pairs. A group shares one request and competing evidence."""
from functools import lru_cache
from pathlib import Path
import json
import random
import re
import zlib

import pyarrow.parquet as pq
import torch

from data_pipeline.knowledge import split
from data_pipeline.omni_fetch import fetch


BASE = "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/"
DIGEST = {
    "qnli-train":"ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c",
    "qnli-validation":"e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169",
    "mnli-train":"49a4a5508b89b8fed2c6e81d2c47d00f4759050a7048c6cc5d95d31122ced3c1",
    "mnli-validation_mismatched":"04aba92823a954be36fe1b69b61eed334c9eb1009daba0dd79f69d77b87c535c",
}
TOKEN = re.compile(r"\w+|[^\w\s]")


@lru_cache(maxsize=100000)
def index(w):
    return 1+zlib.crc32(w.encode())%32766


def encode(q,text,answer=""):
    query = TOKEN.findall(q.casefold())[:32]
    body = TOKEN.findall(text.casefold())
    focus = TOKEN.findall(answer.casefold())
    if not query or not body:
        raise ValueError("Non-empty query and evidence required")
    start = 0
    if focus:
        hit = next((i for i,w in enumerate(body) if w==focus[0] and body[i:i+len(focus)]==focus),None)
        if hit is None:
            raise ValueError("Proposed answer missing from evidence")
        start = max(0,hit-24)
    body = body[start:start+64]
    words = query+[""]*(32-len(query))+body+[""]*(64-len(body))
    ids = [index(w) if w else 0 for w in words]
    marked = [0]*96
    if focus:
        a = 32+hit-start
        marked[a:min(a+len(focus),96)] = [1]*min(len(focus),96-a)
    return ids,marked


def natural(folder,task,dev):
    part = ("validation" if task=="qnli" else "validation_mismatched") if dev else "train"
    name = task+"-"+part
    file = fetch(BASE+task+"/"+part+"-00000-of-00001.parquet",folder/(name+".parquet"),DIGEST[name])
    reader = pq.ParquetFile(file)
    rng = random.Random(131)
    for batch in reader.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            if task=="mnli" and not dev and rng.random()>.23:
                continue
            q,text = (row["question"],row["sentence"]) if task=="qnli" else (row["hypothesis"],row["premise"])
            if q.strip() and text.strip() and row["label"]>=0:
                yield [(q,text,"",row["label"])]


def contrast(dev):
    """Keep the same names, event words and years on both sides of each contrast."""
    rng = random.Random(114+dev)
    names = ("Orchid Falcon Rowan Linden Hazel Cedar Finch Onyx".split() if dev else
             "Aster Lark Moss Birch Wren Iris Coral Reed Dawn Lake Opal Fern Ash Dale Brook Stone".split())
    for i in range(400 if dev else 3200):
        a,b,c = rng.sample(names,3)
        y = rng.randrange(1930,2015)
        z = y+rng.randrange(2,10)
        verb = rng.choice(["helped","replaced","defeated","hired","followed","visited"])
        direction = [(f"{a} {verb} {b}.",f"{a} {verb} {b}, while {c} watched.",
                      f"{b} {verb} {a}, while {c} watched.",1),
                     (f"{a} {verb} {b}.",f"{b} was {verb} by {a}.",f"{a} was {verb} by {b}.",1)]
        time = [(f"{a} arrived before {b}.",f"{b} arrived in {z}. {a} arrived in {y}.",
                 f"{b} arrived in {y}. {a} arrived in {z}.",2),
                (f"{a} left after {b}.",f"{a} left in {z}. {b} left in {y}.",
                 f"{a} left in {y}. {b} left in {z}.",2)]
        cause = [(f"{a} caused {b}.",f"{b} occurred because of {a}.",f"{a} occurred because of {b}.",1),
                 (f"{a} caused {b}.",f"{a} led to {b}.",f"{a} occurred before {b}.",1)]
        for family,patterns in (("direction",direction),("temporal",time),("causal",cause)):
            q,pos,neg,label = patterns[i%2]
            yield family,[(q,pos,"",0),(q,neg,"",label),
                          (q,f"{c} and {b} discussed {a}.","",1)]


def spans(root,dev):
    data = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))["data"]
    for article in data:
        if split(article["title"])!=int(dev):
            continue
        for p in article["paragraphs"]:
            for item in p["qas"][:2]:
                a = item["answers"][0]
                text = p["context"]
                correct = a["text"]
                if not correct.strip() or correct not in text:
                    continue
                rivals = [r["answers"][0]["text"] for r in p["qas"]
                          if r["answers"][0]["text"].strip() and r["answers"][0]["text"] in text
                          and r["answers"][0]["text"].lower() not in correct.lower()
                          and correct.lower() not in r["answers"][0]["text"].lower()]
                if rivals:
                    # Partial word annotations cannot be represented by a whole-token mask.
                    try:
                        encode(item["question"],text,correct)
                        encode(item["question"],text,rivals[0])
                    except ValueError:
                        continue
                    yield [(item["question"],text,correct,0),(item["question"],text,rivals[0],1)]


def build(root):
    folder = root/"meaning"
    folder.mkdir(exist_ok=True)
    for dev in (True,False):
        data = {task:list(natural(folder,task,dev)) for task in ("qnli","mnli")}
        data["span"] = list(spans(root,dev))
        for family,group in contrast(dev):
            data.setdefault(family,[]).append(group)
        for name,groups in data.items():
            if len(groups[0])==1:
                pairs = {}
                for ((q,t,a,y),) in groups:
                    pairs.setdefault(q,[]).append((q,t,a,y))
                groups = [v[:3] for v in pairs.values()]
            examples,labels,group_ids = [],[],[]
            for i,group in enumerate(groups):
                for q,t,a,y in group:
                    examples.append(encode(q,t,a))
                    labels.append(y)
                    group_ids.append(i)
            print(name,dev,len(groups),len(examples),flush=True)
            torch.save(dict(x=torch.tensor(examples,dtype=torch.int16),y=torch.tensor(labels),
                            groups=torch.tensor(group_ids)),folder/f"{name}-{int(dev)}.pt")


if __name__=="__main__":
    build(Path("train/runs"))
