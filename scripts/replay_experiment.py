"""Train a randomly initialized read projection with a depth curriculum and optional replay."""
import argparse
import json
from pathlib import Path

import torch

from balanced_worlds import AddressedWorkspace, N, ROOMS, examples


def train(seed, replay, steps, device, align):
    torch.manual_seed(seed)
    model = AddressedWorkspace(1, N, ROOMS, identity=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    memory = []
    rng = torch.Generator().manual_seed(seed)
    for depth in (1, 2, 3):
        # One randomly selected query per training world. Only room labels supervise.
        x, y = examples(seed*10 + depth, steps*128, depth)
        idx = torch.arange(0, len(y), ROOMS) + torch.randint(ROOMS, (steps*128,), generator=rng)
        x, y = x[idx].to(device), y[idx].to(device)
        model.steps = depth
        for batch_x, batch_y in zip(x.split(128), y.split(128)):
            if replay and memory:
                old_x, old_y = memory[int(torch.randint(len(memory), (), generator=rng))]
                ids = torch.randint(len(old_x), (32,), generator=rng, device="cpu").to(device)
                batch_x = torch.cat((batch_x[:96], old_x[ids]))
                batch_y = torch.cat((batch_y[:96], old_y[ids]))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch_x), batch_y)
            if align:
                # Self-supervised address matching. No destination or path labels.
                keys = model.address.weight
                similarity = model.read(keys) @ keys.T / keys.size(-1)**.5
                loss = loss + torch.nn.functional.cross_entropy(
                    similarity, torch.arange(len(keys), device=device)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        memory.append((x[:1024].clone(), y[:1024].clone()))
    return model.eval()


@torch.no_grad()
def measure(model, device):
    # Fresh independent worlds, each with four different queries at each depth.
    test = [(x.to(device), y.to(device)) for x, y in (examples(20261224, 512, d) for d in range(1, 6))]
    results = {}
    for k in (1, 2, 3, 4, 5, 8):
        model.steps = k
        results[k] = [float((model(x).argmax(-1) == y).float().mean()) for x, y in test]
    adaptive = []
    for x, y in test:
        logits, reads = model.adaptive(x)
        adaptive.append([float((logits.argmax(-1) == y).float().mean()), float(reads.float().mean())])
    return dict(inference=results, adaptive=adaptive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=267)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with args.output.open("x", encoding="utf8") as out:
        for seed in (42, 43, 44):
            for replay in (False, True):
                model = train(seed, replay, args.steps, args.device, args.align)
                row = dict(seed=seed, replay=replay, align=args.align, device=args.device, steps=3*args.steps,
                           **measure(model, args.device))
                print(json.dumps(row), file=out, flush=True)
                print(seed, replay, row["adaptive"], flush=True)
                torch.save(model.state_dict(), args.output.with_suffix(f".{seed}.{int(replay)}.pt"))
