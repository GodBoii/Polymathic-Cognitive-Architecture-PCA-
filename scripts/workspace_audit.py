"""Separate prompt conditioning from repeated latent refinement on fixed questions."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.omni_eval import load


@torch.inference_mode()
def compare(model, x, starts):
    pos = torch.arange(x.size(1), device=x.device)
    prompt = x.masked_fill(pos >= starts[:, None], 3)[:, :int(starts.max())]
    y = x[:, 1:].masked_fill((pos[1:] < starts[:, None]) | x[:, 1:].eq(3), -100)
    padding = prompt.eq(3)
    src = model._run_encoder(model._add_positions_and_modality(model.pieces(prompt), 0), padding)
    seed = model.latent_seed.expand(len(x), -1, -1)
    anchor = seed + model.source_to_latent(model.latent_norm_1(seed), src, src,
                                           key_padding_mask=padding, need_weights=False)[0]
    z = model._run_latents(src, padding)[0]
    gate = model.prompt_gate.sigmoid()
    full = seed.lerp(z, gate)
    row = torch.arange(len(x), device=x.device)
    result = dict(tokens=int(y.ne(-100).sum()), count=len(x))
    for name, memory in [("seed", seed), ("anchor", seed.lerp(anchor, gate)), ("full", full),
                         ("shuffled", full.roll(1, 0)), ("ungated", z)]:
        logits = model.piece_logits(x[:, :-1], memory)
        result[name] = F.cross_entropy(logits.transpose(1, 2), y, reduction="sum").item()
        if name == "full":
            pred = logits.argmax(2)
            result["first"] = int((pred[row, starts-1] == x[row, starts]).sum())
            result["exact"] = int(((pred == y) | (y == -100)).all(1).sum())
            result["eos"] = int((pred[y == 2] == 2).sum())
            result["distinct_first"] = pred[row, starts-1].unique().numel()
    return result


def main():
    from collections import Counter
    torch.set_num_threads(2)
    root = Path("train/runs")
    model, _, step, _ = load(root/"continual/latest.pt", "cuda")
    print(json.dumps(dict(step=step, gate=model.prompt_gate.sigmoid().item())))
    with np.load(root/"knowledge/examples.npz") as d:
        ids, starts, codes, split = (d[k] for k in ("ids", "starts", "language", "split"))
    for group, mask in [("reading", codes=="reading"), ("english", codes=="en"),
                        ("multilingual", codes!="reading")]:
        for part in (0, 1):
            ix = np.random.default_rng(71).choice(np.flatnonzero(mask & (split==part)), 288, replace=False)
            counts = Counter()
            for batch in ix.reshape(-1, 24):
                x = torch.tensor(ids[batch], device="cuda", dtype=torch.long)
                counts.update(compare(model, x[:, :int(x.ne(3).sum(1).max())],
                                      torch.tensor(starts[batch], device="cuda")))
            print(json.dumps(dict(group=group, split=part, **counts)), flush=True)


if __name__ == "__main__":
    main()
