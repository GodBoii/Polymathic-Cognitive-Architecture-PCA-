"""Mix additional QA with the previous media and replay streams."""
import numpy as np
import torch

from data_pipeline.adaptive import Expanded
from data_pipeline.spatial import SCENES, spatial_batch


class Curriculum(Expanded):
    def __init__(self, root, history):
        super().__init__(root, history)
        with np.load(root.parent/"knowledge/examples.npz") as data:
            offset = len(self.instructions)
            self.instructions = torch.cat((self.instructions, torch.from_numpy(data["ids"])))
            self.starts = torch.cat((self.starts, torch.from_numpy(data["starts"])))
            self.articles = torch.from_numpy(data["articles"]).long()
            reading = data["language"] == "reading"
            split = data["split"]
            for kind, mask in [("reading", reading), ("multilingual", ~reading)]:
                self.extended[kind] = [(offset+np.flatnonzero(mask & (split == i))).tolist()
                                       for i in range(3)]
        self.spatial = (range(len(SCENES)-400), range(len(SCENES)-400, len(SCENES)-200),
                        range(len(SCENES)-200, len(SCENES)))

    def extra(self, kind, ix, device):
        if kind in ("reading", "multilingual"):
            kind = "instruction"
        return super().extra(kind, ix, device)

    def sample(self, kind, rng, device):
        if kind == "articles":
            offsets = [rng.randrange(len(self.articles)-128) for _ in range(12)]
            return torch.stack([self.articles[i:i+129] for i in offsets]).to(device)
        if kind in ("reading", "multilingual"):
            return self.extra(kind, rng.sample(self.extended[kind][0], 10), device)
        if kind == "spatial":
            return spatial_batch(rng.sample(self.spatial[0], 24), device)
        return super().sample(kind, rng, device)
