"""Extra paired and instruction data, separate development and reporting splits."""
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.grid_words import WORDS
from data_pipeline.omni_batches import Corpus
from data_pipeline.unified_pairs import tokens


class Expanded(Corpus):
    def __init__(self, root, history, replay=True):
        super().__init__(root, history, count=10, replay=replay)
        extra = root.parent / "next-data"
        self.extended = {}
        # The first eight shards keep their original training and test partitions.
        new_held = [x for x in self.indices["scene"][1] if x[0] >= 8]
        self.indices["scene"][1] = [x for x in self.indices["scene"][1] if x[0] < 8]
        self.extended["scene"] = [self.indices["scene"][0], new_held[::2], new_held[1::2]]
        with np.load(extra/"instructions.npz") as d:
            self.instructions = torch.from_numpy(d["ids"])
            self.starts = torch.from_numpy(d["starts"])
            self.extended["instruction"] = [np.flatnonzero(d["split"] == i).tolist() for i in range(3)]
        with np.load(extra/"paired.npz") as d:
            self.av_wave = torch.from_numpy(d["waves"])
            self.av_clips = torch.from_numpy(d["clips"])
            self.av_labels = torch.from_numpy(d["labels"])
            self.extended["av"] = [np.flatnonzero(d["split"] == i).tolist() for i in range(3)]
            if not np.array_equal(d["names"][::2], d["names"][1::2]):
                raise ValueError("Incorrect same-utterance pairing")
            speakers = [set(d["speakers"][ix]) for ix in self.extended["av"]]
            if sum(map(len, speakers)) != len(set.union(*speakers)):
                raise ValueError("Speaker leakage")

    def extra(self, kind, ix, device):
        if kind == "instruction":
            x = self.instructions[ix].long()
            x = x[:, :int(x.ne(3).sum(1).max())]
            targets = x[:, 1:].clone()
            prefix = torch.arange(1, x.size(1))[None] < self.starts[ix][:, None]
            targets[prefix | targets.eq(3)] = -100
            return x.to(device), targets.to(device)
        if kind == "scene":
            return super().batch(kind, len(ix), random.Random(42), device, selected=ix)
        if kind != "av":
            raise ValueError(kind)
        y = self.av_labels[ix]
        text = pad_sequence([tokens(WORDS[int(k)]) for k in y], batch_first=True, padding_value=3)
        def video(indices):
            return self.av_clips[indices].permute(0, 1, 4, 2, 3).to(device).float() / 127.5 - 1
        return (self.av_wave[ix].to(device), video(ix), y.to(device), text.to(device),
                video([j ^ 1 for j in ix]))

    def sample(self, kind, rng, device):
        sizes = {"av": 6, "instruction": 10, "scene": 8, "language": 12, "speech": 12,
                 "video": 8, "replay": 4}
        size = sizes[kind]
        if kind in self.extended:
            ix = rng.sample(self.extended[kind][0], size)
            return self.extra(kind, ix, device)
        return super().batch(kind, size, rng, device)
