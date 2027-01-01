"""Prepare supplemental train-only supervision for the focused curriculum."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

from data_pipeline.instruction_pairs import example
from data_pipeline.knowledge import split
from data_pipeline.omni_fetch import fetch

HF = "https://huggingface.co/datasets/"
FILES = {
    "nq.parquet": (HF+"google-research-datasets/nq_open/resolve/5dd9790a83002ad084ddeb7c420dc716852c6f28/nq_open/train-00000-of-00001.parquet",
                   "25d3a544324f900b31ebc05a3a5686bdd5b9b42738133500675c3f20eee7d83a"),
    "boolq.parquet": (HF+"google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/train-00000-of-00001.parquet",
                      "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623"),
    "squad2.parquet": (HF+"rajpurkar/squad_v2/resolve/3ffb306f725f7d2ce8394bc1873b24868140c412/squad_v2/train-00000-of-00001.parquet",
                       "f6da32ffb482ff463ad056477740d1bb284b96a45db3a08bee6a225ca6abf291"),
    "captions.json": ("https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json",
                      "462663b401a451f9d1f8b9d0c7fc7dffc387b5392a8d2b5e5d5e5393e4893bfb"),
}


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def exclusions(root, sp):
    blocked = set()
    for path in (root/"knowledge/examples.npz", root/"next-data/instructions.npz"):
        with np.load(path) as d:
            ids, starts = d["ids"], d["starts"]
            for i in np.flatnonzero(d["split"] != 0):
                text = sp.decode(ids[i, :starts[i]].tolist())
                blocked.add(key(text.rsplit("Question:", 1)[-1].rsplit("Answer:", 1)[0]))
    for article in json.loads((root/"joint/dev-v1.1.json").read_text(encoding="utf8"))["data"]:
        for paragraph in article["paragraphs"]:
            blocked.update(key(q["question"]) for q in paragraph["qas"])
    return blocked


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(1024):
        yield from batch.to_pylist()


def build(root):
    folder = root/"foundation"
    for name, (url, digest) in FILES.items():
        fetch(url, folder/name, digest)
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    blocked = exclusions(root, sp)
    counts = Counter()
    for source in ("nq", "boolq"):
        ids, starts = [], []
        for row in rows(folder/f"{source}.parquet"):
            question = row["question"].strip()
            norm = key(question)
            if not norm or norm in blocked or split(norm):
                continue
            if source == "nq":
                if not row["answer"]:
                    continue
                answer = row["answer"][0]
                context = ""
            else:
                answer = "yes" if row["answer"] else "no"
                context = row["passage"]
            item = example(sp, dict(instruction=question, context=context, response=answer))
            if item is None or 0 in item[0]:
                continue
            ids.append(item[0])
            starts.append(item[1])
            blocked.add(norm)
        np.savez_compressed(folder/f"{source}-train.npz", ids=np.stack(ids), starts=starts)
        counts[source] = len(ids)
        print(source, len(ids), flush=True)

    with (folder/"unsupported.jsonl").open("w", encoding="utf8") as out:
        for row in rows(folder/"squad2.parquet"):
            q, passage = row["question"], row["context"]
            if row["answers"]["text"] or split(row["title"]) or key(q) in blocked:
                continue
            if not 3 <= len(q.split()) <= 22 or len(passage) > 1000:
                continue
            blocked.add(key(q))
            out.write(json.dumps([passage, q])+"\n")
            counts["unsupported"] += 1
    lookup = {}
    for i in range(10):
        with np.load(root/"omni-data"/f"scenes-{i:02}.npz") as shard:
            for j, image_id in enumerate(shard["ids"]):
                if int(image_id) % 20:
                    lookup[int(image_id)] = (i, j)
    with (folder/"paired-scenes.jsonl").open("w", encoding="utf8") as out:
        seen = set()
        for row in json.loads((folder/"captions.json").read_text(encoding="utf8")):
            ident = int(row["image_id"].split("_")[-1])
            caption = " ".join(row["caption"].split())
            if ident not in lookup or not 4 <= len(caption.encode()) <= 238 or (ident, caption) in seen:
                continue
            seen.add((ident, caption))
            out.write(json.dumps([*lookup[ident], caption])+"\n")
            counts["captions"] += 1
        counts["images"] = len({i for i, _ in seen})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    build(Path("train/runs"))
