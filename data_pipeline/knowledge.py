"""Prepare locally partitioned MKQA, SQuAD and article continuation examples."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

from data_pipeline.instruction_pairs import example
from data_pipeline.omni_fetch import fetch


def split(key):
    bucket = hashlib.sha256(key.casefold().encode()).digest()[0] % 20
    return bucket + 1 if bucket < 2 else 0


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    mk = fetch("https://raw.githubusercontent.com/apple/ml-mkqa/main/dataset/mkqa.jsonl.gz",
               root/"mkqa.jsonl.gz", "f77ac6bf6306e98816c5c047880db71a3c67d2f1491b169896d63e9bb14ef3d3")
    sq = fetch("https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
               root/"squad.json", "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955")
    sp = spm.SentencePieceProcessor(model_file=str(root.parent/"omni-data/pieces.model"))
    seen = {" ".join(json.loads(line)["instruction"].split()).casefold()
            for line in (root.parent/"next-data/instructions.jsonl").read_text(encoding="utf8").splitlines()}
    rows, offsets, partitions, languages = [], [], [], []

    def add(question, answer, context, part, language):
        pair = example(sp, dict(instruction=question, response=answer, context=context))
        if pair is None or pair[2] in seen or 0 in pair[0]:
            return
        ids, offset, key = pair
        seen.add(key)
        rows.append(ids)
        offsets.append(offset)
        partitions.append(part)
        languages.append(language)

    with gzip.open(mk, "rt", encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            part = split(" ".join(row["query"].split()))
            for lang, question in row["queries"].items():
                answers = [a["text"] for a in row["answers"][lang] if a.get("text")
                           and a["type"] not in ("unanswerable", "long_answer")]
                if answers:
                    add(question, ", ".join(dict.fromkeys(answers)), "", part, lang)
    stream = []
    for article in json.loads(sq.read_text(encoding="utf8"))["data"]:
        part = split(article["title"])
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            if part == 0:
                stream.extend(sp.encode(context, add_bos=True, add_eos=True))
            for qa in paragraph["qas"]:
                add(qa["question"], qa["answers"][0]["text"], context, part, "reading")
    for lang in sorted(set(languages)):
        print(lang, np.bincount(np.asarray(partitions)[np.asarray(languages) == lang]))
    print("article tokens", len(stream))
    np.savez_compressed(root/"examples.npz", ids=np.stack(rows), starts=offsets,
                        split=partitions, language=languages, articles=np.asarray(stream, dtype=np.int16))


if __name__ == "__main__":
    prepare(Path("train/runs/knowledge"))
