"""Paired transfer probes. Reference values are used only for scoring."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from model_core.grounded_decoder import generate
from model_core.inference import Session
from train.factual_memory import curriculum
from data_pipeline.topic_research import recent, group


def cases(folder):
    facts = defaultdict(dict)
    for relation, subject, value in curriculum(folder):
        facts[relation][subject] = value
    rng = random.Random(5172)
    elements = sorted(facts["number"].keys() & facts["symbol"].keys())
    for _ in range(8):
        a, b = rng.sample(elements, 2)
        x, y = int(facts["number"][a]), int(facts["number"][b])
        for left, right in ((a,b),(b,a)):
            yield "higher", f"Between {left} and {right}, which has the higher atomic number?", a if x>y else b
            yield "lower", f"Between {left} and {right}, which has the lower atomic number?", a if x<y else b
            yield "symbol", f"Of {left} and {right}, give the chemical symbol of the element with the greater atomic number.", facts["symbol"][a if x>y else b]
        yield "gap", f"How large is the difference in atomic numbers for {a} versus {b}?", str(abs(x-y))
        yield "sum", f"What do the atomic numbers of {a} and {b} add up to?", str(x+y)
        for kind, event in (("planet", "discovered"), ("paper", "published")):
            a1, b1 = rng.sample(sorted(facts[kind]), 2)
            first, second = int(facts[kind][a1]), int(facts[kind][b1])
            yield kind, f"Which came earlier, {a1} or {b1}, by year {event}?", (
                "Equal" if first == second else a1 if first<second else b1)
            yield "years", f"How many years apart were {a1} and {b1} {event}?", str(abs(first-second))
        c, d = rng.sample(sorted(facts["capital"]), 2)
        yield "capitals", f"Of the capitals of {c} and {d}, which comes first alphabetically?", min(
            facts["capital"][c],facts["capital"][d],key=str.casefold)
        yield "missing", f"Which element has the higher atomic number, {a} or Zorvium{_}?", "Unknown"
        yield "unsupported", f"Which element is heavier, {a} or {b}?", "Unknown"
    unseen = [r for r in recent(folder) if r["agreed"] and group(r)<2 and r["kind"]=="planet"]
    for row in rng.sample(unseen, 16):
        yield "unseen", f"When was the exoplanet {row['subject']} discovered?", row["value"]
    for a in rng.sample(elements, 12):
        yield "single", f"What is the atomic number of {a}?", facts["number"][a]


def fresh_cases(folder):
    data = defaultdict(dict)
    for k, s, a in curriculum(folder):
        data[k][s] = a
    rng = random.Random(9264)
    for _ in range(12):
        a,b = rng.sample(sorted(data["number"]), 2)
        x,y = int(data["number"][a]), int(data["number"][b])
        yield "higher", f"Consider {a} alongside {b}. Which has a larger atomic number?", a if x>y else b
        yield "lower_symbol", f"For {a} and {b}, report the symbol belonging to the lower atomic number.", data["symbol"][a if x<y else b]
        yield "gap", f"By how much do {a} and {b} differ in atomic number?", str(abs(x-y))
        yield "sum", f"Total atomic number of {a} together with {b}?", str(x+y)
        left,right = rng.sample(sorted(data["planet"]), 2)
        lx, rx = int(data["planet"][left]), int(data["planet"][right])
        yield "later", f"Was {left} or {right} discovered more recently?", "Equal" if lx==rx else left if lx>rx else right
        yield "missing", f"Give the sum of the atomic numbers of {a} and Zyxium{_}.", "Unknown"
        yield "unsupported", f"Which of {a} and {b} melts at a lower temperature?", "Unknown"


def run(path, probes, fresh=False):
    results, stats = [], defaultdict(Counter)
    with Session(path, device="cpu") as s:
        for kind, question, gold in probes:
            answer = generate(s, question, limit=16)
            correct = answer.casefold() == gold.casefold()
            bucket = stats[kind]
            bucket["n"] += 1
            bucket["correct"] += int(correct)
            bucket["unknown"] += int(answer == "Unknown")
            bucket["wrong_attempt"] += int(not correct and answer != "Unknown")
            results.append(dict(kind=kind, question=question, expected=gold, answer=answer))
    report = dict(metrics=stats, examples=results)
    path.with_suffix(".fresh.json" if fresh else ".transfer.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(path.name, json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    probes = list((fresh_cases if args.fresh else cases)(Path("train/runs/private/foundation/auto/web")))
    for path in args.paths:
        run(path, probes, args.fresh)
