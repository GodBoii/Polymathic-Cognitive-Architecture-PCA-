"""Small paired corpora, loaded once for deterministic replay."""
import hashlib
import json
import wave
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.multimodal_dataset_loader import _load_image, _load_wav


def tokens(text, limit=128):
    data = text.encode("utf-8")
    if not text.strip() or len(data) + 2 > limit:
        raise ValueError(f"Expected nonempty caption of at most {limit - 2} UTF-8 bytes")
    return torch.tensor([1, *(x + 4 for x in data), 2])


def decode(row):
    data = []
    for x in row.tolist():
        if x == 2:
            break
        if x >= 4:
            data.append(x - 4)
    return bytes(data).decode("utf-8", errors="replace")


def field_views(image):
    """Color/shape prior for the controlled single-ink dataset."""
    color = image.amax((2, 3), keepdim=True).expand_as(image)
    shape = image.amax(1, keepdim=True).expand_as(image)
    return color, shape


def describe_fields(model, sources, length=128):
    if "text" in sources:
        raise ValueError("Field prompts require media-only inputs")
    first = next(iter(sources.values()))
    parts = []
    if getattr(model, "color_shape", False):
        if set(sources) != {"image"}:
            raise ValueError("Color and shape views require a single image")
        views = [{"image": v} for v in field_views(first)]
    else:
        views = [sources, sources]
    for index, source in zip(("0", "1"), views):
        prompt = tokens(index).to(first.device).expand(len(first), -1)
        ids = model.generate(dict(source, text=prompt), ["text"], length)["text"]
        parts.append([decode(row) for row in ids])
    return [" ".join(row) for row in zip(*parts)]


def digits(g, av=False):
    from sklearn.datasets import load_digits

    data = load_digits()
    image = torch.tensor(data.images, dtype=torch.float32)[:, None] / 8 - 1
    image = torch.nn.functional.interpolate(image, size=g.side).expand(-1, 3, -1, -1)
    rows = {"text": torch.stack([tokens(str(x)) for x in data.target]), "image": image}
    if av:
        # Artificial sensor pulses and translating frames, not speech or natural video.
        t = torch.arange(g.samples)
        y = torch.tensor(data.target, dtype=torch.long)[:, None]
        rows["audio"] = (0.6 * ((t // 32) == (2 * y + 1)).float())[:, None]
        rows["video"] = torch.stack([image.roll(i, -1) for i in range(g.frames)], 1)
    return tuple({k: x[s] for k, x in rows.items()} for s in (slice(0, 1437), slice(1437, None)))


def read_clip(path, g):
    from PIL import Image

    with Image.open(path) as clip:
        if getattr(clip, "n_frames", 1) != g.frames:
            raise ValueError(f"Expected {g.frames} frames in {path}")
        frames = []
        for i in range(g.frames):
            clip.seek(i)
            pixels = clip.convert("RGB").resize((g.side, g.side)).tobytes()
            frames.append(torch.frombuffer(bytearray(pixels), dtype=torch.uint8)
                          .reshape(g.side, g.side, 3).permute(2, 0, 1).float() / 127.5 - 1)
    return torch.stack(frames)


def read_media(key, path, g):
    if key == "image":
        return _load_image(path, g.side)
    if key == "video":
        return read_clip(path, g)
    if key != "audio":
        raise ValueError(f"Unknown media kind {key}")
    with wave.open(str(path)) as wav:
        if wav.getframerate() != 8000 or wav.getnframes() != g.samples:
            raise ValueError(f"Expected {g.samples} samples at 8 kHz in {path}")
    return _load_wav(path, g.samples)


def manifest(path: Path, g):
    root = path.resolve().parent
    groups = {"train": [], "val": []}
    seen = {}
    kinds = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        split = row.pop("split")
        caption = tokens(row.pop("text"))
        if split not in groups or "image" not in row or (kinds and set(row) != kinds):
            raise ValueError("Expected train/val, image and consistent optional modalities")
        kinds = set(row)
        item = {"text": caption}
        for key, filename in sorted(row.items()):
            file = (root / filename).resolve()
            if not file.is_relative_to(root):
                raise ValueError("Path outside manifest directory")
            item[key] = read_media(key, file, g)
            digest = hashlib.sha256(item[key].numpy().tobytes()).digest()
            if seen.setdefault((key, digest), split) != split:
                raise ValueError(f"Duplicate {key} across train/val: {filename}")
        groups[split].append(item)
    if any(len(items) < 2 for items in groups.values()):
        raise ValueError("Need at least two examples per split")
    return tuple({"text": pad_sequence([i["text"] for i in items], batch_first=True, padding_value=3),
                  **{k: torch.stack([i[k] for i in items]) for k in sorted(kinds)}}
                 for items in groups.values())


def fingerprint(splits):
    checksum = hashlib.sha256()
    for split in splits:
        for key, x in sorted(split.items()):
            checksum.update(f"{key}:{x.shape}:{x.dtype}".encode())
            checksum.update(x.numpy().tobytes())
    return checksum.hexdigest()
