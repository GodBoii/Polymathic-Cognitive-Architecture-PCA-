"""Inspect failures on the controlled color/digit task. No validation fitting."""
import argparse
import json
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression

from data_pipeline.unified_pairs import decode, describe_fields, fingerprint, manifest
from scripts.unified_generate import load
from scripts.unified_pairs import COLORS


def score(actual, expected):
    def part(text, i):
        words = text.split()
        return words[i] if len(words) > i else ""

    return dict(exact=sum(a == b for a, b in zip(actual, expected)),
                color=sum(part(a, 0) == part(b, 0) for a, b in zip(actual, expected)),
                digit=sum(part(a, 1) == part(b, 1) for a, b in zip(actual, expected)),
                n=len(actual))


def audit(path, checkpoints):
    for checkpoint in checkpoints:
        model, _ = load(checkpoint)
        train, val = manifest(path, model.geometry)
        settings = torch.load(checkpoint, weights_only=True, map_location="cpu")["settings"]
        if fingerprint((train, val)) != settings["data"]:
            raise ValueError("Data mismatch")
        expected = [decode(t) for t in val["text"]]
        labels = [decode(t) for t in train["text"]]
        if set(labels) & set(expected):
            raise ValueError("Expected disjoint caption pairs")
        actual = []
        for x in val["image"].split(32):
            if model.caption_fields:
                actual.extend(describe_fields(model, {"image": x}, 16))
            else:
                actual.extend(decode(t) for t in model.generate({"image": x}, ["text"], 16)["text"])
        # Shape is invariant to channel permutation. Color is the strongest channel.
        def shape(data):
            return data["image"].amax(1).flatten(1).numpy()

        classifier = LogisticRegression(max_iter=1000).fit(shape(train), [t.split()[1] for t in labels])
        colors = val["image"].mean((2, 3)).argmax(1)
        baseline = [f"{COLORS[c]} {word}" for c, word in zip(colors, classifier.predict(shape(val)))]
        result = dict(model=score(actual, expected), structured=score(baseline, expected),
                      examples=list(zip(expected[:10], actual[:10])))
        print(checkpoint, result)
        (checkpoint.parent / "composition.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    audit(args.manifest, args.checkpoints)
