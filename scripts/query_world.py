"""Ask an aligned checkpoint about an explicit set of object locations."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.addressed_workspace import AddressedWorkspace

ROOMS = ("kitchen", "hall", "garden", "office")
ENTITIES = 20


def encode(facts, query):
    if not isinstance(facts, dict) or not 1 <= len(facts) <= ENTITIES or query not in facts:
        raise ValueError("Provide 1 to 20 objects including the query")
    if set(facts).intersection(ROOMS):
        raise ValueError("Object names must differ from room names")
    index = {name: i for i, name in enumerate(facts)}
    index.update({room: ENTITIES+i for i, room in enumerate(ROOMS)})
    destinations = list(range(ENTITIES))
    for obj, target in facts.items():
        if target not in index:
            raise ValueError(f"Unknown destination {target}")
        destinations[index[obj]] = index[target]
    for obj in facts:
        seen = set()
        while obj in facts:
            if obj in seen:
                raise ValueError("Containment cycles have no terminal room")
            seen.add(obj)
            obj = facts[obj]
    return torch.tensor([[index[query], *destinations]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--facts", type=json.loads, default={
        "ball": "pouch", "pouch": "box", "box": "crate", "crate": "cart",
        "cart": "kitchen", "book": "hall", "key": "garden",
    })
    parser.add_argument("--query", default="ball")
    args = parser.parse_args()
    model = AddressedWorkspace(1, ENTITIES, len(ROOMS))
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    x = encode(args.facts, args.query)
    logits, reads = model.eval().adaptive(x, limit=ENTITIES)
    print(json.dumps(dict(facts=args.facts, query=args.query, predicted_room=ROOMS[int(logits.argmax())],
                          reads=int(reads.item())), indent=2))


if __name__ == "__main__":
    main()
