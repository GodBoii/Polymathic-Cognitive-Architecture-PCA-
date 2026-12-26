"""Build a reproducible image-caption manifest with unseen attribute combinations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

COLORS = ("red", "green", "blue")
NAMES = "zero one two three four five six seven eight nine".split()


def build(root):
    data = load_digits()
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    with (root / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for i, (x, digit) in enumerate(zip(data.images, data.target)):
            train = i < 1437
            held = digit % len(COLORS)
            channel = (held + rng.integers(1, 3)) % 3 if train else held
            pixels = np.zeros((8, 8, 3), dtype=np.uint8)
            pixels[:, :, channel] = np.rint(x * (255 / 16)).astype(np.uint8)
            image = f"{i}.png"
            Image.fromarray(pixels).save(root / image)
            print(json.dumps(dict(image=image, split="train" if train else "val",
                                  text=f"{COLORS[channel]} {NAMES[digit]}")), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
