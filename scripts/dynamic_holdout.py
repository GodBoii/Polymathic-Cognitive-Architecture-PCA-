"""Separate phrasing audit. Keep these prompts out of the event training vocabulary."""
import argparse
import json
from pathlib import Path

import torch

from query_dynamic import Retrieval, ask, load_models, load_reader

# Expected room None requires explicit abstention. Rejections count as failures.
PROMPTS = [
    ("A green cup is in the trunk. Priya carries the trunk into the hall. "
     "She removes the green cup from the trunk. She takes the trunk to the office.",
     "Where is the green cup?", "hall"),
    ("The white bag is called parcel. Coin sits in parcel. "
     "Rae carried the white bag to kitchen and walked to office.",
     "Where was coin one action ago?", "kitchen"),
    ("The ticket is in the folder. The folder is in the case. "
     "Lee carries case to office and hides the folder. They go to garden.",
     "Where is ticket?", "garden"),
    ("Sam enters hall. Sam grabs toy. Sam gives toy to Jo. Jo takes toy to garden.",
     "Where was toy after event 3?", None),
    ("Badge is inside can. Can is moved by Rowan to garden. Rowan loses can. "
     "Rowan moves can to kitchen.", "Where was badge previously?", "garden"),
    ("A bell is inside a pouch. The pouch is in a box. The box is in a cart. "
     "Ari moves the cart to the kitchen and moves the box to the office.",
     "Where is the bell?", "office"),
    ("The apple is in the bag. Nina brings the bag to the hall.",
     "Where is the apple?", "hall"),
    ("Tom moves the box to the office. Before leaving, Tom leaves the box there.",
     "Where is box?", "office"),
    ("After putting the ring in the case, Ana went to the kitchen with the case.",
     "Where is the ring?", "kitchen"),
    ("Pencil is in case. Ada goes to office. Ada picks case up and goes to garden.",
     "Where is pencil?", "garden"),
    ("Lee moves the book to the garden. It is then moved to the office.",
     "Where is book?", "office"),
    ("A marble is in the box. Robin carries it to the hall.",
     "Where is the marble?", "hall"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with args.output.open("x", encoding="utf8") as log:
        for seed in (42, 43, 44):
            reader = load_reader(args.root/"dynamic"/f"event.{seed}.pt")
            renderer, model = load_models(args.root/"language_v2"/f"reader.{seed}.pt",
                                          args.root/"structured"/f"aligned.{seed}.0.pt")
            memory = Retrieval(model)
            for story, query, gold in PROMPTS:
                try:
                    response = ask(reader, renderer, memory, story, [query])["answers"][0]
                    actual, detail = response["room"], response["answer"]
                except ValueError as error:
                    actual, detail = "reject", str(error)
                print(json.dumps(dict(seed=seed, story=story, question=query, expected=gold,
                                      actual=actual, passed=gold == actual, detail=detail)), file=log)


if __name__ == "__main__":
    main()
