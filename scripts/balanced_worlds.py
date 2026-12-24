"""Four independent chains per world. Every question has three matched counterfactuals."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from world_experiment import Direct, make_model, predict

N, ROOMS = 20, 4


def examples(seed, count, depth=None):
    rng = np.random.default_rng(seed)
    chains = rng.random((count, N)).argsort(1).reshape(count, ROOMS, 5)
    parent = np.empty((count, N), dtype=np.int64)
    b = np.arange(count)
    parent[b[:, None, None], chains[:, :, 1:]] = chains[:, :, :-1]
    parent[b[:, None], chains[:, :, 0]] = N + np.arange(ROOMS)
    if depth is None:
        y = rng.integers(ROOMS, size=count)
        query = chains[b, y, rng.integers(3, size=count)]
    else:
        y = np.tile(np.arange(ROOMS), count)
        query = chains[:, :, depth-1].flatten()
        parent = np.repeat(parent, ROOMS, axis=0)
    return torch.from_numpy(np.column_stack((query, parent))), torch.from_numpy(y)


class AddressedWorkspace(nn.Module):
    """Task-specific control with explicit addresses and terminal self-links.

    Each update retrieves a soft mixture of parent embeddings. There is no
    intermediate supervision. The shared representation supplies a strong
    inductive bias for matching object references to their addresses.
    """
    def __init__(self, steps):
        super().__init__()
        self.steps = steps
        self.address = nn.Embedding(N + ROOMS, 48)
        self.read = nn.Linear(48, 48, bias=False)
        nn.init.eye_(self.read.weight)
        self.render = nn.Linear(48, ROOMS)

    def forward(self, x, swap=False):
        state = self.address(x[:, 0])
        keys = self.address.weight
        ends = keys[N:].expand(len(x), -1, -1)
        values = torch.cat((self.address(x[:, 1:]), ends), dim=1)
        for _ in range(self.steps):
            weights = (self.read(state) @ keys.T / 48**.5).softmax(dim=-1)
            state = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return self.render(state.roll(1, 0) if swap else state)


def model_for(kind):
    if kind.startswith("read"):
        return AddressedWorkspace(int(kind[4:]))
    if kind.startswith("direct"):
        model = Direct(48, int(kind[6:]), vocab=N+ROOMS, length=N+1)
    else:
        model = make_model(kind, objects=N)
    return model


def evaluate(model, x, swap=False):
    if isinstance(model, AddressedWorkspace):
        return model(x, swap)
    return predict(model, x, swap, objects=N)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", default=["direct5", "0", "1", "4", "read1", "read4"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = [(x.to(device), y.to(device)) for x, y in
            (examples(123456, 256, d) for d in range(1, 6))]
    with args.output.open("x", encoding="utf8") as out:
        for seed in args.seeds:
            train_x, train_y = examples(seed, args.steps * 128)
            train_x, train_y = train_x.to(device), train_y.to(device)
            for kind in args.models:
                torch.manual_seed(seed)
                model = model_for(kind).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, .0002)
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for x, y in zip(train_x.split(128), train_y.split(128)):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(evaluate(model, x), y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                if device == "cuda":
                    torch.cuda.synchronize()
                row = dict(seed=seed, kind=kind, steps=args.steps, device=device, batch=128,
                           params=sum(p.numel() for p in model.parameters()),
                           seconds=round(time.perf_counter()-start, 3),
                           peak_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
                model.eval()
                with torch.no_grad():
                    def scores(swap=False):
                        return [float((evaluate(model, x, swap).argmax(-1) == y).float().mean())
                                for x, y in test]
                    row["accuracy"] = scores()
                    if not isinstance(model, Direct):
                        row["swapped"] = scores(True)
                        row["inference"] = {}
                        for depth in (0, 1, 2, 3, 4, 5, 8):
                            if isinstance(model, AddressedWorkspace):
                                model.steps = depth
                            else:
                                model.cfg.imagination_steps = depth
                            row["inference"][depth] = scores()
                print(json.dumps(row), file=out, flush=True)
                print(seed, kind, row["accuracy"], flush=True)


if __name__ == "__main__":
    main()
