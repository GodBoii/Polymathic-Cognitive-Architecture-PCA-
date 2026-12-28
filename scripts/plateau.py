"""Record live decisions before evaluating alternatives. Keep questions and predictions local."""
import json
import random
from pathlib import Path

import torch

from model_core.inference import Session
from scripts.independent_qa import sample
from scripts.knowledge_audit import questions


def record(root):
    folder = root / "private"
    torch.set_num_threads(2)
    with Session(folder/"natural.pt", device="cuda", library=root/"library") as session:
        transfer = sample(root, fresh=True)
        used = {q for _, q, _ in random.Random(1984).sample(transfer, 128)}
        held = random.Random(191).sample([row for row in transfer if row[1] not in used], 128)
        for name, rows in [("mkqa", questions(root, session.sp, 2)),
                           ("transfer", [(q, sorted(a)) for _, q, a in held])]:
            path = folder / f"baseline-{name}.jsonl"
            with path.with_suffix(".tmp").open("w", encoding="utf8") as out:
                hits = attempts = 0
                for n, (q, gold) in enumerate(rows, 1):
                    result = session.plan(q).render()
                    answers = [gold] if isinstance(gold, str) else gold
                    attempts += result["answer"] is not None
                    hits += result["answer"] in answers
                    print(json.dumps([q, answers, result]), file=out)
                    if n % 50 == 0:
                        print(name, n, hits, attempts, flush=True)
            path.with_suffix(".tmp").replace(path)
            print(name, n, hits, attempts, flush=True)


if __name__ == "__main__":
    record(Path("train/runs"))
