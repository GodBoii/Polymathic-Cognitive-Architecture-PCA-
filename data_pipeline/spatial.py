"""Procedural 16-cubed scenes with disjoint combinations across partitions."""
from itertools import product
import random

import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.unified_pairs import tokens


SHAPES = ("sphere", "cube", "cylinder")
SCENES = list(product(range(3), range(2), range(7), range(7), range(7)))
random.Random(148).shuffle(SCENES)


def caption(scene):
    shape, size, x, y, z = scene
    return f"{'large' if size else 'small'} {SHAPES[shape]} at x{x} y{y} z{z}"


def voxels(scenes):
    coords = torch.arange(16, device=scenes.device)
    grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), -1)
    xyz = scenes[:, None, None, None, 2:] + 5
    delta = (grid - xyz).abs()
    kind, radius = scenes[:, :2].T
    radius = radius[:, None, None, None] + 2
    cube = delta.amax(-1) <= radius
    ball = delta.square().sum(-1) <= radius.square()
    cylinder = cube & (delta[..., :2].square().sum(-1) <= radius.square())
    return torch.stack((ball, cube, cylinder), 1)[torch.arange(len(kind), device=kind.device), kind]


def spatial_batch(indices, device):
    rows = [SCENES[i] for i in indices]
    text = pad_sequence([tokens(caption(row)) for row in rows], batch_first=True, padding_value=3)
    scene = torch.tensor(rows, device=device)
    return text.to(device), scene, voxels(scene)
