"""Reproducible multimodal batches with file-backed RGB data."""
import struct
import zipfile

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.art_stream import ArtStream
from data_pipeline.grounding import choose_batch, supervision
from data_pipeline.objects import describe
from data_pipeline.omni_media import DIGITS, WORDS
from data_pipeline.unified_pairs import tokens


def map_images(path, count):
    # np.savez writes uncompressed NPY members. Read only the pages used by a batch.
    with zipfile.ZipFile(path) as z, path.open("rb") as f:
        member = z.getinfo("rgb.npy")
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Expected uncompressed RGB data")
        f.seek(member.header_offset + 26)
        filename, extra = struct.unpack("<HH", f.read(4))
        f.seek(filename + extra, 1)
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unexpected NPY header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (count, 128, 128, 3) or fortran or dtype != np.uint8:
            raise ValueError("Bad scene format")
        return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=f.tell())


class Corpus:
    def __init__(self, root, history, count=8, replay=True):
        self.root = root
        self.history = history
        self.scenes = []
        self.indices = {name: [[], []] for name in ("scene", "speech", "video")}
        seen = set()
        for i in range(count):
            path = root / f"scenes-{i:02}.npz"
            with np.load(path) as data:
                ids, boxes = data["ids"], data["boxes"]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("Duplicate image id")
            seen.update(ids)
            self.scenes.append((map_images(path, len(ids)), boxes))
            for j, identity in enumerate(ids):
                self.indices["scene"][int(identity % 20 == 0)].append((i, j))
        with np.load(root / "speech.npz") as data:
            self.wave = torch.from_numpy(data["waves"])
            self.digits = torch.from_numpy(data["labels"])
            self.partition("speech", data["held"])
        with np.load(root / "actions.npz") as data:
            self.clips = torch.from_numpy(data["clips"])
            self.actions = torch.from_numpy(data["labels"])
            self.partition("video", data["held"])
        with np.load(root / "language.npz") as data:
            self.text = [torch.from_numpy(data[k]).long() for k in ("train", "val")]
        if replay:
            self.old = ArtStream(root.parent / "art-inbox", history, enrich=True)

    def partition(self, kind, held):
        for i, test in enumerate(held):
            self.indices[kind][int(test)].append(i)

    def counts(self):
        return {k: list(map(len, v)) for k, v in self.indices.items()} | {"language": list(map(len, self.text))}

    def batch(self, kind, size, rng, device, test=False, selected=None):
        def pad(strings):
            return pad_sequence([tokens(t, 240) for t in strings], batch_first=True, padding_value=3).to(device)
        if kind == "replay":
            if test:
                raise ValueError("Use frozen Studio validation")
            ix = choose_batch(self.old, size, rng)
            return self.old.batch(ix, device, rng=rng) + supervision(self.old, ix, device)
        if kind == "language":
            stream = self.text[int(test)]
            offsets = [rng.randrange(len(stream)-128) for _ in range(size)]
            return torch.stack([stream[i:i+129] for i in offsets]).to(device)
        ix = selected if selected is not None else rng.sample(self.indices[kind][int(test)], size)
        if kind == "scene":
            pixels = np.stack([self.scenes[i][0][j] for i, j in ix])
            boxes = np.stack([self.scenes[i][1][j] for i, j in ix])
            images = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1
            return images, torch.from_numpy(boxes).to(device), pad([describe(b) for b in boxes])
        if kind == "speech":
            labels = self.digits[ix]
            return self.wave[ix].to(device), labels.to(device), pad([DIGITS[n] for n in labels])
        if kind == "video":
            labels = self.actions[ix]
            windows = []
            for i in ix:
                stride = 5 if test else rng.randrange(2, 9)
                start = 8 if test else rng.randrange(32-3*stride)
                windows.append(self.clips[i, start:start+4*stride:stride])
            video = torch.stack(windows).permute(0, 1, 4, 2, 3).to(device).float() / 127.5 - 1
            return video, labels.to(device), pad([WORDS[n] for n in labels])
        raise ValueError(kind)
