"""A separate controlled transfer test with new names, verbs, years and sentence frames."""
from collections import Counter
from pathlib import Path
import random

import torch


def examples():
    rng = random.Random(77829)
    for _ in range(160):
        a,b,c = rng.sample(["Yara","Gregor","Jin","Rafi","Selma","Ursula","Mateo","Luz"],3)
        verb = rng.choice(["advised","challenged","congratulated","contacted"])
        lo = rng.randrange(1740,1840)
        hi = lo+rng.randrange(5,35)
        mid = rng.randrange(lo+1,hi)
        outside = rng.choice([lo-2,hi+3])
        yield "role",f"{b} was {verb} by {a}.",f"At sunset, {a} {verb} {b}.",f"At sunset, {b} {verb} {a}."
        yield "distractor",f"{a} {verb} {b}.",f"{c} left and then {a} {verb} {b}.",f"{a} left and then {c} {verb} {b}."
        yield "interval",f"{a} lived here in {mid}.",f"From {lo} to {hi}, {a} lived here.",f"From {hi} to {hi+4}, {a} lived here."
        yield "interval_end",f"{a} served in {hi}.",f"{a} served between {lo} and {hi+1}.",f"{a} served between {lo} and {mid}."
        yield "ordering",f"{a} moved before {b}.",f"{b} moved during {hi}, and {a} moved during {lo}.",f"{b} moved during {lo}, and {a} moved during {hi}."
        yield "cause",f"{a} caused {b}.",f"According to {c}, {b} happened because of {a}.",f"According to {c}, {a} happened because of {b}."
        yield "precedence",f"{a} caused {b}.",f"{a} directly caused {b}.",f"{a} began shortly before {b}."
        yield "irrelevant_date",f"{a} served in {mid}.",f"{a} served from {lo} to {hi}. {b} started in {outside}.",f"{b} served from {lo} to {hi}. {a} started in {outside}."


if __name__=="__main__":
    from model_core.event_bridge import evaluate
    torch.set_num_threads(2)
    evaluate(Path("train/runs/meaning"),list(examples()))
