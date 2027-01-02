"""Build grouped, train-only reasoning examples and separate transfer probes."""
from collections import Counter
import json
from pathlib import Path
import random

import sentencepiece as spm

from data_pipeline.instruction_pairs import example
from data_pipeline.knowledge import split
from data_pipeline.omni_fetch import fetch
from data_pipeline.transfer_training import HF, exclusions, key, rows


SOURCES = {
    "commonsense": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155",
                    "b0449767ed986bfc2ca52b1244a46ef12f732756727f3cb0a4ab69ac8b3d282b"),
    "qasc": ("allenai/qasc", "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070",
             "b9a297b5ab55f1605c7682ffbb7042c26d7ecb9ff1e1aa5a820d4e791c8302d1"),
    "quartz": ("allenai/quartz", "28c1dbb56caf81799296cb17892fa73402e23464",
               "edeb1fa716d945ee198c9f5ce5ab6cad4d847e714ff7463834dee422c8450035"),
}


def record(name, row):
    choices = row["choices"]
    labels = choices["label"]
    options = [s.strip() for s in choices["text"]]
    if len(options) != len(labels) or len(set(labels)) != len(labels):
        raise ValueError("Mismatched choice labels")
    if not all(options) or len({key(s) for s in options}) != len(options):
        return None
    answer = options[labels.index(row["answerKey"])]
    question = row["question"].strip()
    if name == "qasc":
        context = " ".join(row[k].strip().rstrip(".")+"." for k in ("fact1", "fact2"))
        group = key(row["fact2"])
    elif name == "quartz":
        context = row["para"].strip()
        group = key(context)
    else:
        context = ""
        group = key(row["question_concept"])
    return dict(source=name, question=question, context=context, options=options,
                answer=answer, group=group)


def render(item, rng, show_choices=True):
    options = item["options"].copy()
    rng.shuffle(options)
    prompt = item["question"]
    if show_choices:
        prompt += " Choices: " + " | ".join(options)
    return prompt, item["context"], item["answer"]


def build(root):
    folder = root/"foundation"
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    blocked = exclusions(root, sp)
    for corpus in ("boolq", "nq", "squad2"):
        blocked.update(key(row["question"]) for row in rows(folder/f"{corpus}.parquet"))
    counts = Counter()
    rng = random.Random(273)
    target = folder/"reasoning.jsonl"
    with target.with_suffix(".tmp").open("w", encoding="utf8") as out:
        for name, (repo, revision, sha) in SOURCES.items():
            url = f"{HF}{repo}/resolve/{revision}/data/train-00000-of-00001.parquet"
            for row in rows(fetch(url, folder/f"{name}.parquet", sha)):
                item = record(name, row)
                norm = key(row["question"])
                if not item or not norm or norm in blocked or not item["group"]:
                    continue
                question, context, answer = render(item, rng)
                pair = example(sp, dict(instruction=question, context=context, response=answer), length=244)
                if pair is None or 0 in pair[0]:
                    continue
                blocked.add(norm)
                item["split"] = split(item["group"])
                counts[name, item["split"]] += 1
                out.write(json.dumps(item)+"\n")
    if any(not counts[name, part] for name in SOURCES for part in range(3)):
        raise ValueError(f"Incomplete reasoning splits {counts}")
    target.with_suffix(".tmp").replace(target)
    print(counts, flush=True)


if __name__ == "__main__":
    build(Path("train/runs"))
