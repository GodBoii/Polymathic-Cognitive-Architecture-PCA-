"""Freeze two new reporting sets before changing PCA or fitting any weights."""
import hashlib
import json
from pathlib import Path
import random

from data_pipeline.web_holdout import read,key
from data_pipeline.omni_fetch import fetch

SCI = "https://huggingface.co/datasets/allenai/scitail/resolve/0cc4353235b289165dfde1c7c5d1be983f99ce44/snli_format/test-00000-of-00001.parquet"
SHA = "9814bcb18de316ee02bb533626bee2ed8db03bed7b0bd6d0deb9d66536ded627"


def reserve(root):
    folder = root/"native"
    out = root/"meaning"
    out.mkdir(exist_ok=True)
    fetch(SCI,out/"snli_format-test.parquet",SHA)
    used,seen = set(),set()
    for part in ("fit","check","blind","final"):
        for q,_,subject in json.loads((folder/f"web-{part}.json").read_text(encoding="utf8")):
            used.add(subject)
            seen.add(key(q))
    for part in ("train","dev","test","transfer"):
        seen.update(key(json.loads(line)[0]) for line in
                    (folder/f"{part}.jsonl").read_text(encoding="utf8").splitlines())
    for line in (folder/"clauses.jsonl").read_text(encoding="utf8").splitlines():
        used.add(key(json.loads(line)[1]))
    pool = list(read(folder,"test"))
    random.Random(16007).shuffle(pool)
    sample = []
    for q,ans,subject in pool:
        if subject not in used and key(q) not in seen:
            sample.append([q,ans,subject])
            used.add(subject)
            seen.add(key(q))
        if len(sample)==128:
            break
    if len(sample)!=128:
        raise ValueError("Insufficient unseen subjects")
    content = json.dumps(sample).encode()
    path = out/"reserved.json"
    if path.exists() and path.read_bytes()!=content:
        raise ValueError("Reserved sample changed")
    path.write_bytes(content)
    print("WebQuestions",len(sample),hashlib.sha256(content).hexdigest())


if __name__=="__main__":
    reserve(Path("train/runs"))
