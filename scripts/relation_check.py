"""Counterfactual checks on generated comparison chains, including contradictory evidence."""
from collections import Counter
import json
from pathlib import Path
import random

import torch

from model_core.inference import Session
from model_core.order import INVERSE


def check(session):
    rng = random.Random(140)
    totals = Counter()
    names = ["Asha","Beth","Claire","Dev","Erin","Frank","Gia","Hana","Io","Jay","Kay","Lee"]
    for _ in range(200):
        group = rng.sample(names,rng.randrange(3,10))
        high = rng.choice(list(INVERSE))
        low = INVERSE[high]
        facts = [f"{a} is {high} than {b}." if rng.randrange(2) else f"{b} is {low} than {a}."
                 for a,b in zip(group,group[1:])]
        rng.shuffle(facts)
        a,b = group[0],group[-1]
        distractor = "faster" if high!="faster" else "taller"
        facts.append(f"{b} is {distractor} than {a}.")
        for query,expected in ((high,a),(low,b)):
            question = f"Who is {query}, {b} or {a}?"
            result = session.answer(question," ".join(facts))
            totals["answered"] += result["answer"]==expected
            totals["connected"] += 1
            for kind,rows in (("cycle",facts+[f"{b} is {high} than {a}."]),("disconnected",facts[1:])):
                result = session.answer(question," ".join(rows))
                totals[kind+"_rejected"] += result["answer"] is None
    return totals


if __name__=="__main__":
    torch.set_num_threads(2)
    with Session(Path("train/runs/joint/pca.pt")) as session:
        print(json.dumps(check(session)))
