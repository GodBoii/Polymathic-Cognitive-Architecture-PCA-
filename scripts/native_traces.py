"""Generate question-only trajectories for learning, development and two evaluations."""
from pathlib import Path
import json
import random
import time

import numpy as np
import sentencepiece as spm
import torch

from model_core.native_reader import Native


def rows(root):
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    with np.load(root/"knowledge/examples.npz") as data:
        language,parts = data["language"],data["split"]
        ids,starts = data["ids"],data["starts"]
    seen = set()
    for part,name in enumerate(("train","dev","test")):
        result = []
        for i in np.flatnonzero((language=="en") & (parts==part)):
            seq = ids[i].tolist()
            q = sp.decode(seq[:starts[i]]).removeprefix("Question: ").removesuffix(" Answer:")
            result.append((q,[sp.decode(seq[starts[i]:seq.index(2)])]))
        if not part:
            result = random.Random(827).sample(result,900)
        if seen.intersection(q for q,_ in result):
            raise ValueError("Question overlap")
        seen.update(q for q,_ in result)
        yield name,result
    data = json.loads((root/"joint/dev-v1.1.json").read_text(encoding="utf8"))
    previous = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))
    exclude = {a["title"] for a in previous["data"]}
    pool = [(qa["question"],sorted({r["text"] for r in qa["answers"]}))
            for a in data["data"] if a["title"] not in exclude for p in a["paragraphs"]
            for qa in p["qas"] if qa["question"] not in seen and len(qa["question"].split())<25]
    yield "transfer",random.Random(6219).sample(pool,128)


def run(root):
    torch.set_num_threads(2)
    model = Native(root,"cuda")
    try:
        start = time.monotonic()
        for name,data in rows(root):
            path = root/f"native/{name}.jsonl"
            with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
                for i,(q,answers) in enumerate(data,1):
                    trace = model.trace(q)
                    print(json.dumps([q,answers,trace]),file=out)
                    if i==10 or i%100==0 or i==len(data):
                        print(name,i,round(time.monotonic()-start,1),flush=True)
            path.with_suffix(".tmp").replace(path)
    finally:
        model.close()


if __name__=="__main__":
    run(Path("train/runs"))
