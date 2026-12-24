"""Group sources before packing. Reject held-out rows sharing a 32-token span."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as spm


def documents(root):
    seen = set()
    for path in sorted(root.rglob("*.txt")):
        text = unicodedata.normalize("NFKC", path.read_text(encoding="utf8", errors="replace"))
        canonical = " ".join(text.split())
        key = hashlib.sha256(canonical.encode()).hexdigest()
        if not canonical or key in seen:
            continue
        seen.add(key)
        paper = re.fullmatch(r"(\d{4}\.\d{4,5})(?:v\d+)?", path.stem)
        group = paper[1] if paper else key
        bucket = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
        split = {0: "eval", 1: "test"}.get(bucket, "train")
        yield split, dict(source=path.relative_to(root).as_posix(), sha256=key, group=group), text


def fingerprints(rows):
    # Equal spans always hash identically. Collisions only discard extra held-out rows.
    result = np.zeros((len(rows), rows.shape[1] - 31), dtype=np.uint64)
    for i in range(32):
        result *= 1000003
        result += rows[:, i:i+result.shape[1]]
    return result


def build(root, out, vocab, length):
    if not 512 <= vocab <= 65536 or length < 32:
        raise ValueError("Need vocabulary 512..65536 and sequence length >=32")
    out.mkdir(parents=True, exist_ok=False)
    parts = {name: [] for name in ("train", "eval", "test")}
    for split, meta, text in documents(root):
        parts[split].append((meta, text))
    if not all(parts.values()):
        raise ValueError("Not enough independent documents for all splits")
    model = out / "tokenizer.model"
    lines = (line for _, text in parts["train"] for line in text.splitlines() if line.strip())
    with model.open("wb") as stream:
        spm.SentencePieceTrainer.train(sentence_iterator=lines, model_writer=stream, model_type="bpe",
                                      vocab_size=vocab, character_coverage=.9995, num_threads=2,
                                      shuffle_input_sentence=False, bos_id=1, eos_id=2, pad_id=3,
                                      unk_id=0, minloglevel=2)
    tokenizer = spm.SentencePieceProcessor(model_file=str(model))
    previous = []
    for name, docs in parts.items():
        folder = out / name
        folder.mkdir()
        vectors = [np.asarray([1, *tokenizer.encode(text), 2], dtype=np.uint16) for _, text in docs]
        ids = np.concatenate(vectors)
        rows = ids[:len(ids)//length*length].reshape(-1, length)
        before = len(rows)
        if previous:
            hashes = fingerprints(rows)
            keep = np.ones(len(rows), dtype=bool)
            for prior in previous:
                idx = np.searchsorted(prior, hashes)
                keep &= ~(prior[idx.clip(max=len(prior)-1)] == hashes).any(axis=1)
            rows = rows[keep]
        if not len(rows):
            raise ValueError(f"No usable rows in {name}")
        if name != "test":
            previous.append(np.sort(fingerprints(rows).ravel()))
        path = folder / f"{name}.npy"
        np.save(path, rows)
        manifest = dict(config=dict(seq_len=length, vocab_size=vocab, tokenizer_model="../tokenizer.model",
                                    tokenizer_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                                    special_ids=dict(unk=0, bos=1, eos=2, pad=3)),
                        sources=[meta for meta, _ in docs], rejected_rows=before-len(rows),
                        num_shards=1, shards=[dict(path=path.name, num_sequences=len(rows),
                                                  seq_len=length, dtype="uint16", shard_id=0)])
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        print(name, len(docs), "documents", len(rows), "rows", before-len(rows), "filtered", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("raw_data_corpus"))
    parser.add_argument("--output", type=Path, default=Path("data_pipeline/artifacts/clean"))
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--length", type=int, default=128)
    args = parser.parse_args()
    build(args.input, args.output, args.vocab, args.length)
