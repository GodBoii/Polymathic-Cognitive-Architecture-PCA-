"""Stream deduplicated documents into disjoint token files as sources arrive."""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
from filelock import FileLock

from data_pipeline.foundation_sources import SOURCES
from data_pipeline.omni_fetch import checksum


def document(name, row):
    if name == "math":
        return f"Question: {row['question']}\nAnswer: {row['answer']}"
    if name == "science":
        return f"{row['support']}\nQuestion: {row['question']}\nAnswer: {row['correct_answer']}"
    if name in ("challenge", "easy"):
        choices = row["choices"]
        answer = choices["text"][choices["label"].index(row["answerKey"])]
        return f"Question: {row['question']}\nAnswer: {answer}"
    return row["text"] or ""


def batches(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            files = [p for p in archive.namelist() if p.endswith(".txt")]
            for i in range(0, len(files), 16):
                yield [{"text": archive.read(p).decode("utf-8")} for p in files[i:i+16]]
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield batch.to_pylist()


def partition(text):
    key = hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()
    return key, "dev" if int.from_bytes(key[:4], "big") % 100 == 0 else "train"


def blocks(path, name, seen):
    for batch in batches(path):
        result = {"train": [], "dev": []}
        for row in batch:
            text = document(name, row)
            if not isinstance(text, str):
                raise ValueError(f"Missing text in {path}")
            text = text.strip()
            if len(text) < 32 or "\x00" in text:
                continue
            key, split = partition(text)
            if key in seen:
                continue
            seen.add(key)
            result[split].append(text)
        yield result


def prepare(root, name, path, tokenizer, seen):
    digest = checksum(path)
    if name in SOURCES and digest != SOURCES[name][1]:
        raise ValueError(f"Unexpected shard {name}")
    target = root/name
    if (target/"ready.json").exists():
        info = json.loads((target/"ready.json").read_text())
        if info["sha256"] != digest:
            raise ValueError(f"Source changed for {name}")
        with (target/"keys").open("rb") as keys:
            seen.update(iter(lambda: keys.read(32), b""))
        return
    target.mkdir(exist_ok=True)
    counts = dict(train=0, dev=0)
    with (target/"train.bin").open("wb") as train, (target/"dev.bin").open("wb") as dev, \
            (target/"keys").open("wb") as keys:
        for batch in blocks(path, name, seen):
            for split, out in (("train", train), ("dev", dev)):
                texts = batch[split]
                if not texts:
                    continue
                ids = tokenizer.encode(texts, add_bos=True, add_eos=True, num_threads=3)
                out.write(np.fromiter((i for row in ids for i in row), dtype="<u2").tobytes())
                keys.writelines(partition(t)[0] for t in texts)
                counts[split] += len(texts)
    tokens = {k: (target/f"{k}.bin").stat().st_size//2 for k in counts}
    if min(tokens.values()) < 257:
        raise ValueError(f"Insufficient tokens in {name}")
    info = dict(source=name, sha256=digest, documents=counts, tokens=tokens)
    (target/"ready.tmp").write_text(json.dumps(info))
    (target/"ready.tmp").replace(target/"ready.json")
    print(json.dumps(info), flush=True)


def build(root):
    parent = torch.load(root/"private/expanded.pt", map_location="cpu", mmap=True, weights_only=True)
    tokenizer = spm.SentencePieceProcessor(model_proto=parent["tokenizer"])
    if tokenizer.vocab_size() != 4096:
        raise ValueError("Expected PCA's 4096-piece tokenizer")
    folder = root/"foundation"
    sources = {k: folder/f"{k}.parquet" for k in SOURCES}
    sources["docs"] = folder/"docs.zip"
    sources.update({k: root/"library"/f"{k}.parquet" for k in ("simple","english0","english1","english2")})
    seen = set()
    with FileLock(folder/"build.lock", timeout=0):
        # Populate all saved hashes before admitting additional shards.
        order = sorted(sources, key=lambda k: (not (folder/k/"ready.json").exists(), sources[k].stat().st_size
                                               if sources[k].exists() else float("inf")))
        for name in order:
            path = sources[name]
            if path.exists():
                prepare(folder, name, path, tokenizer, seen)
            else:
                print("Pending download", name, flush=True)


if __name__ == "__main__":
    build(Path("train/runs"))
