"""Evaluate both routes together on questions outside the two prior transfer samples."""
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from scripts.independent_qa import sample
from scripts.paired_reader import Paired


def run(root):
    torch.set_num_threads(2)
    pool = sample(root,fresh=True)
    used = {q for _,q,_ in random.Random(1984).sample(pool,128)}
    used.update(json.loads(line)[0] for line in
                (root/"private/baseline-transfer.jsonl").read_text(encoding="utf8").splitlines())
    rows = random.Random(7331).sample([row for row in pool if row[1] not in used],64)
    reader = Paired(root,"cuda")
    counts = [[0,0] for _ in range(2)]
    with Session(root/"private/natural.pt",device="cuda",library=root/"library") as session:
        for _,q,truth in rows:
            base = session.answer(q)
            review = reader.retry(session,q,base,review=True)
            for tally,result in zip(counts,[base,review]):
                tally[0] += result["answer"] in truth
                tally[1] += result["answer"] is not None
    print(len(rows),counts)


if __name__=="__main__":
    run(Path("train/runs"))
