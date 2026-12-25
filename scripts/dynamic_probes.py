"""Exercise the user-facing path, including ambiguity and deliberately unsupported language."""
import argparse
import json
from pathlib import Path

import torch

from query_dynamic import DEMO, load_models, load_reader, ask, Retrieval

# Format: identifier, category, story, question, expected room or outcome, explicit pronouns.
CASES = [
    ("story", "standard", DEMO, "Where is the ball?", "garden", {}),
    ("named_time", "standard", DEMO, "Where was the ball before John took the ball into the garden?", "kitchen", {}),
    ("late_move", "standard", DEMO, "Where is the box?", "office", {}),
    ("prior", "standard", DEMO, "Where was the ball previously?", "kitchen", {}),
    ("initial_gap", "unknown", DEMO, "Where was the ball before event 2?", None, {}),
    ("drop", "standard", "Alex took box into hall and put it down. They walked to garden.",
     "Where is box?", "hall", {}),
    ("hidden", "standard", "Key is in case. Lee carries case to office. They covered key. They entered hall.",
     "Where is key?", "hall", {}),
    ("handoff", "standard", "Alan carried bin to garden. Alan handed bin to Jane. Jane walked to hall.",
     "Where is bin?", "hall", {}),
    ("declared", "standard", "Tom carries bag to hall. Ava enters office. He goes to garden.",
     "Where is bag?", "garden", {"tom": "he", "ava": "she"}),
    ("temporal_alias", "standard", "Box holds book. Pat carries box to hall. They moved box to garden.",
     "Where was book after Pat carried box to hall?", "hall", {}),
    ("open", "unknown", "Ball is in box. Key is in office.", "Where is ball?", None, {}),
    ("unmentioned", "unknown", "Key is in office.", "Where is ball?", None, {}),
    ("lost", "unknown", "Key is in office. Lee loses key.", "Where is key?", None, {}),
    ("unlocated_holder", "unknown", "Pat picks up the key.", "Where is key?", None, {}),
    ("ambiguous", "invalid", "Tom enters office. Leo enters garden. He moves key to hall.",
     "Where is key?", "reject", {}),
    ("no_focus", "invalid", "Pat moves it to hall.", "Where is it?", "reject", {}),
    ("contradiction", "invalid", "Key is in hall. Key is in office.", "Where is key?", "reject", {}),
    ("cycle", "invalid", "Key is in bag. Bag is in key.", "Where is key?", "reject", {}),
    ("nonempty", "invalid", "Key is in bag. Pat moves the empty bag to hall.", "Where is key?", "reject", {}),
    ("wrong_source", "invalid", "Key is in box. Pat removes key from bag.", "Where is key?", "reject", {}),
    ("repeated", "invalid", "Pat enters office. Pat enters office.", "Where was Pat before Pat entered office?",
     "reject", {}),
    ("negated", "invalid", "Key is not in office.", "Where is key?", "reject", {}),
    ("passive", "challenge", "The box is carried by John to the hall.", "Where is box?", "hall", {}),
    ("from_to", "challenge", "John takes box from kitchen to garden.", "Where is box?", "garden", {}),
    ("alias", "challenge", "The suitcase is also called luggage. Pat carries suitcase to garden.",
     "Where is luggage?", "garden", {}),
    ("multiword", "challenge", "The red ball is in the hall.", "Where is the red ball?", "hall", {}),
    ("combined", "transfer", "The blue crate is called cargo. The white stone is in cargo. "
     "Cargo is taken by Lee from the office to the kitchen. They put it down. They enter the hall.",
     "Where is the white stone?", "kitchen", {}),
    ("alias_time", "transfer", "The red pouch is also called kit. Kai moves kit to garden. "
     "Kai moves kit to hall. Kai moves kit to kitchen.",
     "Where was the red pouch two events ago?", "garden", {}),
    ("passive_history", "transfer", "Key is in bag. Bag is moved by Sam to office. "
     "Sam moves bag to kitchen.", "Where was key after Sam moved bag to office?", "office", {}),
    ("wrong_origin", "transfer", "Coin is in garden. Sam takes coin from office to hall.",
     "Where is coin?", "reject", {}),
    ("alias_conflict", "transfer", "Case is called kit. Box is called kit. Box is in hall.",
     "Where is kit?", "reject", {}),
    ("temporal_range", "transfer", "Sam takes bag to office.",
     "Where was bag three events ago?", "reject", {}),
    ("relative", "challenge", "John carries box to hall. He moved it to garden.",
     "Where was box two actions ago?", None, {}),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            reader = load_reader(args.root/"dynamic"/f"event.{seed}.pt")
            renderer, memory = load_models(args.root/"language_v2"/f"reader.{seed}.pt",
                                            args.root/"structured"/f"aligned.{seed}.0.pt")
            retrieval = Retrieval(memory)
            for tag, category, story, query, expected, cast in CASES:
                try:
                    result = ask(reader, renderer, retrieval, story, [query], cast)["answers"][0]
                    actual, detail = result["room"], result["answer"]
                except ValueError as error:
                    actual, detail = "reject", str(error)
                row = dict(seed=seed, case=tag, category=category, expected=expected,
                           actual=actual, detail=detail, passed=actual == expected)
                print(json.dumps(row), file=out)
                if not row["passed"]:
                    print(seed, tag, detail)


if __name__ == "__main__":
    main()
