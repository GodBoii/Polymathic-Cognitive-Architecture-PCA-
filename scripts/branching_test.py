"""Test independently generated branching worlds and interventions on saved replay runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from balanced_worlds import N, ROOMS, AddressedWorkspace


def branching(seed, depth, count=2048):
    rng = np.random.default_rng(seed)
    order = rng.random((count, N)).argsort(1)
    y = rng.permutation(np.arange(count) % ROOMS)
    parents = np.empty_like(order)
    rows = np.arange(count)
    parents[rows, order[:, 0]] = N + y
    for i in range(1, depth):
        parents[rows, order[:, i]] = order[:, i-1]
    for i in range(depth, N):
        # Each distractor can point to any earlier node or any room.
        links = np.column_stack((order[:, :i], np.tile(N+np.arange(ROOMS), (count, 1))))
        parents[rows, order[:, i]] = links[rows, rng.integers(i+ROOMS, size=count)]
    # Only the final edge of the relevant path changes. The answer must change.
    altered = parents.copy()
    altered[rows, order[:, 0]] = N + (y+1) % ROOMS
    return (torch.tensor(np.column_stack((order[:, depth-1], parents))),
            torch.tensor(np.column_stack((order[:, depth-1], altered))), torch.tensor(y))


@torch.no_grad()
def measure(path):
    model = AddressedWorkspace(1, N, ROOMS)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    result = {}
    for depth in (1, 3, 4, 5, 8, 12, 16, 20):
        x, altered, y = branching(58000+depth, depth)
        logits, used = model.adaptive(x, limit=N)
        changed, _ = model.adaptive(altered, limit=N)
        correct = logits.argmax(1) == y
        both = correct & (changed.argmax(1) == (y+1) % ROOMS)
        result[depth] = dict(accuracy=float(correct.float().mean()), paired=float(both.float().mean()),
                             reads=float(used.float().mean()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for path in args.checkpoints:
        print(json.dumps(dict(checkpoint=path.name, results=measure(path))))
