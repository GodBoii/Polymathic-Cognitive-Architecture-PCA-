"""Bounded acquisition, validation and disjoint lesson pools for autonomous PCA."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import requests

from data_pipeline.instruction_pairs import example
from data_pipeline.transfer_training import HF, key

BABI = "tasksource/babi_nli/resolve/f8d061148ea5612c32b87a4a635c5697bbd4ecfe/"
SOURCES = {
    "science": ("allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/additional/train-00000-of-00001.parquet",
                "d16d719e87efb86ed0a2ac4c8cdf380f7bfb94b602088393674c0a64ce9ed3d3"),
    "deduction": (BABI+"basic-deduction/train-00000-of-00001-e45b0345e6bde5a3.parquet",
                  "6d4f9f56a68efea6de3ed9df7e9752dc17edb6ecd30b4f18669ec04ac42fe268"),
    "tracking": (BABI+"two-supporting-facts/train-00000-of-00001-ea1fe593000ce4c8.parquet",
                 "ba51b30a15ca03fe12aba1d6f906ddb6d4a50dc576c1624167dc37febf477a2b"),
    "time": (BABI+"time-reasoning/train-00000-of-00001-746f9eecfbd27905.parquet",
             "dcbc3c8056f2126cf1df56c1e2473eda344a733934e5596ab76275ae74838693"),
    "coreference": (BABI+"basic-coreference/train-00000-of-00001-6caa9b752f19fb45.parquet",
                    "6aaf5d326cd0340e4d744e9a3c8a48d9d4d3371b0e8b324f42f7b2e7e549bd78"),
    "three_facts": (BABI+"three-supporting-facts/train-00000-of-00001-062561ab74198e86.parquet",
                    "bad43361bafc5e51454456d603ce3dfe028c1b98d33c77e79ff847178ba0d2eb"),
    "yesno": (BABI+"yes-no-questions/train-00000-of-00001-81a6512c9e73b72d.parquet",
              "c4ed364424b317f329c45adcf00d2185e3f51b4e9be419d8a2eaf0fc5f302f6c"),
}


def bucket(group):
    return int.from_bytes(hashlib.sha256(key(group).encode()).digest()[:4], "big") % 10


def acquire(folder, name):
    """Only trusted pinned URLs, with a size cap and verification before parsing."""
    relative, expected = SOURCES[name]
    path = folder/f"{name}.parquet"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(HF+relative, stream=True, timeout=(8, 20)) as r, tmp.open("wb") as out:
            r.raise_for_status()
            for block in r.iter_content(65536):
                if out.tell()+len(block) > 4*1024**2:
                    raise ValueError("Oversized shard")
                out.write(block)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected source bytes")
        tmp.replace(path)
    if path.stat().st_size > 4*1024**2 or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Corrupt cached source")
    return path


def normalize(name, row):
    if name == "science":
        labels, choices = row["choices"]["label"], row["choices"]["text"]
        if (len(labels) != len(choices) or len(set(labels)) != len(labels)
                or len({key(c) for c in choices}) != len(choices)
                or row["answerKey"] not in labels or not .99 <= row["humanScore"] <= 1):
            return None
        question, context = row["question_stem"], row["fact1"]
        answer = choices[labels.index(row["answerKey"])]
    else:
        if row["label"] not in (0, 1):
            return None
        question = "Does the story support this claim? " + row["hypothesis"]
        context = row["premise"]
        answer = "yes" if row["label"] == 1 else "no"
    fields = tuple(" ".join(x.split()) for x in (question, context, answer))
    if any(not key(v) or len(v) > 1500 for v in fields):
        return None
    return fields


def validated(name, records, sp):
    unique = {}
    for row in records:
        item = normalize(name, row)
        if item is None:
            continue
        q, ctx, a = item
        encoded = example(sp, dict(instruction=q, context=ctx, response=a), length=192)
        if encoded is None or 0 in encoded[0]:
            continue
        identity = key(q), key(ctx)
        if identity in unique and unique[identity] != item:
            unique[identity] = None
        else:
            unique[identity] = item
    return [row for row in unique.values() if row is not None]


def exercises(name, split, seed, count):
    """Regenerate labels from raw operands and verify with independent invariants."""
    rng = random.Random(seed)
    found = {}
    for _ in range(count*40):
        if name == "arithmetic":
            x, y = rng.sample(range(1, 151), 2)
            group = f"sum {min(x,y)} {max(x,y)}"
            question = rng.choice([f"Add {x} to {y}.", f"What is the sum of {x} and {y}?",
                                   f"Compute {x} + {y}.", f"Find {x} plus {y}."])
            answer = str(x + y)
            if int(answer)-x != y:
                raise ValueError("Failed arithmetic check")
        elif name == "instructions":
            values = rng.sample(range(10, 300), 3)
            group = "list " + " ".join(map(str, sorted(values)))
            high = rng.choice([True, False])
            question = "Give only the " + ("largest" if high else "smallest") + " number in " + ", ".join(map(str, values)) + "."
            answer = str(sorted(values)[-1 if high else 0])
            if int(answer) != (max(values) if high else min(values)):
                raise ValueError("Failed comparison check")
        else:
            raise ValueError(name)
        if min(bucket(group), 2) == split:
            found[group] = (question, "", answer)
            if len(found) == count:
                return list(found.values())
    raise ValueError("Insufficient unique exercises")


class Lessons:
    def __init__(self, folder, sp):
        self.folder, self.sp = folder, sp
        self.pool = {}

    def refresh(self, cycle):
        from data_pipeline.web_facts import latest, refresh
        web = self.folder/"web"
        refresh(web)
        from data_pipeline.topic_research import lessons, refresh as research
        research(web)
        from train.topic_memory import update
        update(web)
        self.pool.pop("research", None)
        topics = lessons(web, self.sp)
        if min(map(len, topics.values())) >= 8:
            self.pool["research"] = topics
            print(json.dumps(dict(source="research", counts=[len(topics[i]) for i in range(3)])), flush=True)
        self.pool.pop("web_facts", None)
        online = defaultdict(list)
        for data in latest(web):
            for subject, record in sorted(data["verified"].items()):
                group = min(bucket(data["topic"]+" "+subject), 2)
                if data["topic"] == "elements":
                    number, symbol = record["value"]
                    pairs = [(f"What atomic number does {subject} have?", number),
                             (f"Give the chemical symbol for {subject}.", symbol)]
                else:
                    pairs = [(f"Which city serves as the capital of {subject.title()}?", record["value"])]
                for q,a in pairs:
                    pair = example(self.sp, dict(instruction=q, context="", response=a), length=96)
                    if pair is not None and 0 not in pair[0]:
                        online[group].append((q, "", a))
        if min(len(online[i]) for i in range(3)) >= 8:
            self.pool["web_facts"] = online
            print(json.dumps(dict(source="web_facts", counts=[len(online[i]) for i in range(3)])), flush=True)
        for name in list(SOURCES)[:4+cycle]:
            if name in self.pool:
                continue
            try:
                path = acquire(self.folder, name)
                rows = validated(name, pq.read_table(path).to_pylist(), self.sp)
                parts = defaultdict(list)
                for item in rows:
                    # Hold stories (or science prompts) together across all splits.
                    parts[min(bucket(item[0] if name == "science" else item[1]), 2)].append(item)
                if min(len(parts[i]) for i in range(3)) < 16:
                    raise ValueError("Insufficient verified split")
                self.pool[name] = parts
                print(json.dumps(dict(source=name, sha256=SOURCES[name][1],
                                      counts=[len(parts[i]) for i in range(3)])), flush=True)
            except (requests.RequestException, ValueError, KeyError) as error:
                print(json.dumps(dict(quarantined=name, reason=str(error)[:180])), flush=True)

    def probes(self, cycle, split):
        rng = random.Random(809 + cycle*13 + split)
        result = {name: rng.sample(parts[split], min(32, len(parts[split])))
                  for name, parts in self.pool.items()}
        for name in ("arithmetic", "instructions"):
            result[name] = exercises(name, split, rng.getrandbits(32), 32)
        return result

    def training(self, name, cycle, count):
        if name in self.pool:
            rows = self.pool[name][2].copy()
            random.Random(104+cycle).shuffle(rows)
            return rows[:count]
        return exercises(name, 2, 784+cycle, min(count, 4096))
