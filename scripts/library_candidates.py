"""Retrieve documents with question-only inputs. Keep reference labels out of the index."""
import json
from pathlib import Path
import time

import numpy as np
import sentencepiece as spm

from model_core.library import open_index,retrieve


def build(root,part):
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    db = open_index(root/"library/encyclopedia.sqlite")
    with np.load(root/"knowledge/examples.npz") as data:
        ix = np.flatnonzero((data["split"]==part)&(data["language"]=="en"))
        if part==0:
            ix = ix[:1600]
        ids,starts = data["ids"][ix],data["starts"][ix]
    path = root/f"library/retrieved-{part}.jsonl"
    start = time.monotonic()
    try:
        with path.with_suffix(".tmp").open("w",encoding="utf8") as f:
            for i,(row,n) in enumerate(zip(ids,starts)):
                question = sp.decode(row[:n].tolist()).removeprefix("Question: ").removesuffix(" Answer:")
                records = retrieve(db,question)
                print(json.dumps(dict(question=question,candidates=records)),file=f)
                if i%50==0:
                    print(part,i,round(time.monotonic()-start,1),flush=True)
        path.with_suffix(".tmp").replace(path)
    finally:
        db.close()


if __name__=="__main__":
    import sys
    for part in ((0,) if "--train" in sys.argv else (1,2)):
        build(Path("train/runs"),part)
