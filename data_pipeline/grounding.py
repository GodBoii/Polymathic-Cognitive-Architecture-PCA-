"""Evidence for each training image, with source context distinct from pixel observations."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence




def clip(text, limit):
    raw = text.encode()
    if len(raw) <= limit:
        return text
    cropped = raw[:limit].decode(errors="ignore")
    return cropped.rsplit(" ", 1)[0].strip() or cropped


def describe(pixels, item):
    domain = item.get("domain", "art")
    caption = " ".join(item["caption"].split())
    context = " ".join(item["prose"].split())
    if domain == "photos":
        tags = [x.strip() for x in caption.removeprefix("Photo: ").split(",") if x.strip()]
        context = "Stock photograph indexed under " + ", ".join(tags) + "."
        caption = ", ".join(tags[:8])
    elif domain == "patents":
        context = "Patent specification, machine transcription. " + context
    elif domain == "science":
        context = "Nearby astronomy text. " + context
    elif domain == "books":
        context = "Typeset literary excerpt. " + context
    else:
        context = "Museum catalogue. " + context

    # Ignore uniform gray padding when measuring the contents.
    rgb = pixels.astype(np.float32)
    valid = (rgb != 128).any(2)
    if not valid.any():
        valid[:] = True
    y, x = np.where(valid)
    rgb = rgb[y.min():y.max()+1, x.min():x.max()+1]
    h, w = rgb.shape[:2]
    shape = "wide" if w > h * 1.15 else "tall" if h > w * 1.15 else "nearly square"
    light = rgb @ np.array([.213, .715, .072])
    spread = light.std()
    contrast = "low" if spread < 35 else "high" if spread > 70 else "moderate"
    intensity = "dark" if light.mean() < 90 else "light" if light.mean() > 165 else "mid-tone"
    red, green, blue = rgb.mean((0, 1))
    palette = ("mostly neutral" if np.ptp(rgb, axis=2).mean() < 16 else
               "warm" if red > blue + 12 else "cool" if blue > red + 12 else
               "green leaning" if green > max(red, blue) else "mixed")
    halves = [light[:max(1,h//2)], light[h//2:], light[:, :max(1,w//2)], light[:, w//2:]]
    top, bottom, left, right = [a.mean() for a in halves]
    vertical = "top" if top > bottom else "bottom"
    horizontal = "left" if left > right else "right"
    direction = vertical if abs(top-bottom) > abs(left-right) else horizontal
    gap = max(abs(top-bottom), abs(left-right))
    layout = f"brighter at the {direction}" if gap > 15 else "similar brightness across halves"
    visual = f"{shape}, {palette}, {intensity}, {contrast} contrast, {layout}."
    evidence = (f"On a 0-255 scale the top and bottom average {top:.0f} and {bottom:.0f}, "
                f"left and right {left:.0f} and {right:.0f}. Brightness deviation is {spread:.0f}. "
                f"Mean red, green and blue are {red:.0f}, {green:.0f} and {blue:.0f}.")
    return dict(source=item.get("url"), subject=caption, context=context, visual=visual,
                evidence=evidence, domain=domain, id=item["id"])


def detail_text(record):
    subject = clip(record["subject"], 76)
    context = record["context"]
    if record["domain"] == "photos":
        context = record["evidence"]
    return clip(f"{subject}. {record['visual']} {context}", 224)


def choose_batch(stream, size, rng):
    groups = stream.by_domain
    candidates = [k for k, rows in groups.items() if len(rows) >= size]
    if not candidates:
        return rng.sample(range(len(stream.train)), size)
    # Two groups of four by default. Every row has a same-domain competitor.
    first = rng.choices(candidates, weights=[len(groups[k]) for k in candidates])[0]
    other = [k for k in candidates if k != first]
    if size < 4 or not other:
        return rng.sample(groups[first], size)
    second = rng.choices(other, weights=[len(groups[k]) ** .5 for k in other])[0]
    return rng.sample(groups[first], size // 2) + rng.sample(groups[second], size - size // 2)


def supervision(stream, indices, device):
    keys = [stream.train[i][-1] for i in indices]
    domains = [stream.domains[k] for k in keys]
    group = torch.tensor([domains.index(d) for d in domains], device=device)
    descriptions = [stream.details[k] for k in keys]
    return pad_sequence(descriptions, batch_first=True, padding_value=3).to(device), group


def export(stream, path):
    with Path(path).open("w", encoding="utf8") as f:
        for split, rows in (("train", stream.train), ("val", stream.val)):
            for _, _, _, key in rows:
                record = stream.records[key]
                print(json.dumps(dict(split=split, key=key, training_view=detail_text(record), **record),
                                 ensure_ascii=False), file=f)


if __name__ == "__main__":
    import argparse
    from data_pipeline.art_stream import ArtStream
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inbox", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    corpus = ArtStream(args.inbox, state["history"], enrich=True)
    export(corpus, args.out)
    print(len(corpus.records), "image descriptions")
