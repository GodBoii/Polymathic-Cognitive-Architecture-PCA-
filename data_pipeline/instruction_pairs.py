"""Build prompt-disjoint, answer-masked subword examples from Dolly."""
import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm


def example(sp, row, length=256):
    question = " ".join(row["instruction"].split())
    context = " ".join(row["context"].split())
    answer = " ".join(row["response"].split())
    if not answer or not question:
        return None
    prompt = ("Context: " + context + "\n" if context else "") + "Question: " + question + "\nAnswer:"
    prefix = sp.encode(prompt, add_bos=True)
    response = sp.encode(answer, add_eos=True)
    if len(prefix) + len(response) > length:
        return None
    x = np.full(length, 3, dtype=np.int16)
    x[:len(prefix)+len(response)] = prefix + response
    return x, len(prefix), question.casefold()


def prepare(root):
    sp = spm.SentencePieceProcessor(model_file=str(root.parent / "omni-data" / "pieces.model"))
    rows, offsets, split, seen = [], [], [], set()
    for line in (root / "instructions.jsonl").read_text(encoding="utf8").splitlines():
        pair = example(sp, json.loads(line))
        if pair is None:
            continue
        x, start, key = pair
        if key in seen:
            continue
        seen.add(key)
        bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 20
        rows.append(x)
        offsets.append(start)
        split.append(1 if bucket == 0 else 2 if bucket == 1 else 0)
    print("train, dev, test", np.bincount(split))
    np.savez_compressed(root / "instructions.npz", ids=np.stack(rows), starts=offsets, split=split)


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]))
