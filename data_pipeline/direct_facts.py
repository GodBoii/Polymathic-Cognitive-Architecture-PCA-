"""Supplement independent generation with deduplicated short factual answers."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import sentencepiece as spm

from data_pipeline.instruction_pairs import example
from data_pipeline.knowledge import split
from data_pipeline.transfer_training import HF, exclusions, fetch, key, rows
from data_pipeline.foundation import partition, document

SOURCES = {
    "trivia": ("mandarjoshi/trivia_qa/resolve/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f/rc.nocontext/train-00000-of-00001.parquet",
               "455223e4a3ba6977611914d96b1b812fe19a6cd4ea3aef4df381f093b297670c"),
}


def facts(folder):
    for name, (url, digest) in SOURCES.items():
        path = fetch(HF+url, folder/f"{name}.parquet", digest)
        for row in rows(path):
            yield name, row["question"], row["answer"]["value"], key(row["question"])
    for name in ("science", "easy", "challenge"):
        for row in rows(folder/f"{name}.parquet"):
            text = document(name, row)
            if partition(text.strip())[1] == "train":
                yield name, row["question"], text.rsplit("Answer: ", 1)[1], key(row["question"])
    path = fetch("https://raw.githubusercontent.com/mledoze/countries/master/countries.json",
                 folder/"countries.json", "4c986eb85d414980caeaf36cb5bfb0e391715effd28f2f59b949bbcc848af63c")
    for row in json.loads(path.read_text(encoding="utf8")):
        country = row["name"]["common"]
        if row["independent"] and len(row["capital"]) == 1:
            capital = row["capital"][0]
            for q in (f"What is the capital of {country}?", f"Name the capital city of {country}.",
                      f"Which city is the capital of {country}?"):
                yield "geography", q, capital, country
            yield "geography", f"{capital} is the capital of which country?", country, country


def build(root):
    folder = root/"foundation"
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    blocked = exclusions(root, sp)
    for path in [root/"meaning/reserved.json", *(root/"native").glob("web-*.json")]:
        blocked.update(key(q) for q, *_ in json.loads(path.read_text(encoding="utf8")))
    for name in ("nq", "boolq", "squad2", "commonsense", "qasc", "quartz"):
        blocked.update(key(row["question"]) for row in rows(folder/f"{name}.parquet"))
    with np.load(root/"knowledge/examples.npz") as d:
        ids, starts = d["ids"], d["starts"]
        for i in np.flatnonzero(d["language"] == "en"):
            blocked.add(key(sp.decode(ids[i, :starts[i]].tolist()).removeprefix("Question: ").removesuffix(" Answer:")))
    data, counts = [], Counter()
    for name, question, answer, group in facts(folder):
        q, a = " ".join(question.split()), " ".join(answer.split())
        norm = key(q)
        if not norm or norm in blocked or not a:
            continue
        item = example(sp, dict(instruction=q, response=a, context=""), length=96)
        if item is None or 0 in item[0] or len(sp.encode(a)) > 24:
            continue
        blocked.add(norm)
        part = split(group)
        counts[name, part] += 1
        data.append((item[0], item[1], part, name))
    if not data:
        raise ValueError("Empty direct-answer corpus")
    ids, starts, parts, names = zip(*data)
    tmp = folder/"direct.tmp.npz"
    np.savez_compressed(tmp, ids=np.stack(ids), starts=starts, split=parts, source=names)
    tmp.replace(folder/"direct.npz")
    print(counts, flush=True)


if __name__ == "__main__":
    build(Path("train/runs"))
