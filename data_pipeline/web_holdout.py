"""Reserve subject-disjoint questions before training. Only questions reach the live agent."""
import json
from pathlib import Path
import random

import pyarrow.parquet as pq

from data_pipeline.omni_fetch import fetch
from data_pipeline.typed_facts import key


BASE = ("https://huggingface.co/datasets/stanfordnlp/web_questions/resolve/"
        "0e473cbe21d1e91ec18da343644498be6a3f5454/data/")
HASH = {"train":"7b59a32059d001919540ec617afb30d5c06829cbd3159e3da5f915bbd1d973bc",
        "test":"3c81463f22162f645bdbdc0d501cfee9ad7d31bee819b3226f734523741c9faa"}


def read(folder,part):
    path = fetch(BASE+part+"-00000-of-00001.parquet",folder/f"web-{part}.parquet",HASH[part])
    for row in pq.read_table(path).to_pylist():
        subject = key(row["url"].split("/")[-1].replace("_"," "))
        if subject and row["answers"]:
            yield row["question"],row["answers"],subject


def partition(folder):
    seen = set()
    for part in ("train","dev","test","transfer"):
        for line in (folder/f"{part}.jsonl").read_text(encoding="utf8").splitlines():
            seen.add(key(json.loads(line)[0]))
    train = [r for r in read(folder,"train") if key(r[0]) not in seen]
    subjects = {r[2] for r in train}
    seen.update(key(r[0]) for r in train)
    rng = random.Random(202701)
    dev = set(rng.sample(sorted(subjects),160))
    groups = {"fit":[r for r in train if r[2] not in dev],
              "check":[r for r in train if r[2] in dev]}
    test = list(read(folder,"test"))
    rng.shuffle(test)
    groups["blind"] = []
    for q,a,s in test:
        if s in subjects or key(q) in seen:
            continue
        groups["blind"].append((q,a,s))
        subjects.add(s)
        seen.add(key(q))
        if len(groups["blind"])==160:
            break
    if len(groups["blind"])!=160:
        raise ValueError("Not enough distinct subjects")
    for name,rows in groups.items():
        out = folder/f"web-{name}.json"
        data = json.dumps(rows)
        if out.exists() and out.read_text(encoding="utf8")!=data:
            raise ValueError("Existing frozen split changed")
        out.write_text(data,encoding="utf8")
        print(name,len(rows))


if __name__=="__main__":
    partition(Path("train/runs/native"))
