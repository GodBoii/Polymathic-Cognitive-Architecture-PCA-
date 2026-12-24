"""Compare recurrent PCA with a conventional encoder on nested-container lookup."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.config import ModelConfig
from model_core.three_phase_model import ThreePhasePCAModel

OBJECTS, ROOMS = 8, 4


def worlds(rng, count, depth, excluded=None):
    """Position 0 asks about an object. Position i+1 stores object i's parent or room."""
    rows = {}
    while len(rows) < count:
        order = rng.permutation(OBJECTS)
        path = order[:depth]
        parents = np.empty(OBJECTS, dtype=int)
        # Each room appears exactly once. Extra objects add distractor links.
        parents[order[depth-1:depth+ROOMS-1]] = OBJECTS + rng.permutation(ROOMS)
        parents[path[:-1]] = path[1:]
        for i in range(depth + ROOMS - 1, OBJECTS):
            parents[order[i]] = order[rng.integers(i)]
        row = (int(path[0]), *parents.tolist())
        if excluded is None or row not in excluded:
            rows[row] = int(parents[path[-1]] - OBJECTS)
    return rows


def data(seed, steps, batch, device):
    test = {}
    for depth in range(1, 6):
        test[depth] = worlds(np.random.default_rng(9000 + depth), 1024, depth)
    forbidden = set().union(*test.values())
    rng = np.random.default_rng(seed)
    train = []
    for depth in (1, 2, 3):
        train.extend(worlds(rng, (steps * batch + 2) // 3, depth, forbidden).items())
    rng.shuffle(train)

    def tensors(pairs):
        x, y = zip(*pairs)
        return torch.tensor(x, device=device), torch.tensor(y, device=device)

    return tensors(train[:steps * batch]), {d: tensors(t.items()) for d, t in test.items()}


class Direct(nn.Module):
    def __init__(self, width, layers, vocab=12, length=9):
        super().__init__()
        self.tokens = nn.Embedding(vocab, width)
        self.pos = nn.Parameter(torch.randn(1, length, width) * .02)
        nn.init.normal_(self.tokens.weight, std=.02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True,
                                       norm_first=True, activation="gelu") for _ in range(layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, x):
        return self.head(self.blocks(self.tokens(x) + self.pos)[:, 0])


def make_model(kind, width=48, objects=OBJECTS):
    if kind.startswith("direct"):
        return Direct(width, int(kind[6:]))
    cfg = ModelConfig(architecture_kind="three_phase", vocab_size=objects+8, d_model=width,
                      n_heads=4, n_kv_heads=2, n_layers=2, encoder_layers=1, decoder_layers=1,
                      max_seq_len=objects+1, ffn_dim=2*width, imagination_ffn_dim=2*width,
                      imagination_num_latents=8, imagination_steps=int(kind), imagination_heads=4,
                      three_phase_encoder_causal=False, three_phase_causal_latent_workspace=False,
                      three_phase_share_encoder_decoder=False, imagination_update_scale=.5)
    return ThreePhasePCAModel(cfg)


def predict(model, x, swap=False, objects=OBJECTS):
    if isinstance(model, Direct):
        return model(x)
    # Same encoder, workspace and decoder as forward, omitting telemetry and auxiliary losses.
    h = model._run_encoder(model._embed(x), None)
    z = model.latent_seed.expand(len(x), -1, -1)
    z = z + model.token_to_latent(model.latent_norm_1(z), h, h, need_weights=False)[0]
    z = model._refine_latents(z, z)[0]
    if swap:
        z = z.roll(1, 0)
    bos = torch.full_like(x[:, :1], objects+ROOMS)
    decoded = model._run_decoder(model._embed(bos), z, None, None, False)
    return model.lm_head(model.final_norm(decoded))[:, 0, objects:objects+ROOMS]


def run(kind, seed, args, train, test):
    torch.manual_seed(seed)
    model = make_model(kind).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.0002)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for x, y in zip(*(t.split(args.batch) for t in train)):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(predict(model, x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
    if args.device == "cuda":
        torch.cuda.synchronize()
    result = dict(seed=seed, kind=kind, seconds=round(time.perf_counter()-start, 3),
                  params=sum(p.numel() for p in model.parameters()), steps=args.steps,
                  batch=args.batch, device=args.device, torch=str(torch.__version__),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == "cuda" else None)
    model.eval()
    with torch.no_grad():
        def score(swap=False):
            return [float((predict(model, x, swap).argmax(-1) == y).float().mean())
                    for x, y in test.values()]
        result["accuracy"] = score()
        if not isinstance(model, Direct):
            result["swapped"] = score(True)
            result["inference"] = {}
            for depth in (0, 1, 2, 4, 8):
                model.cfg.imagination_steps = depth
                result["inference"][depth] = score()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", default=["direct4", "0", "1", "4", "direct7"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.steps * args.batch > 1000000:
        parser.error("Use 1 to 1,000,000 training examples")
    torch.set_num_threads(4)
    with args.output.open("x", encoding="utf8") as out:
        for seed in args.seeds:
            train, test = data(seed, args.steps, args.batch, args.device)
            for kind in args.models:
                result = run(kind, seed, args, train, test)
                print(json.dumps(result), file=out, flush=True)
                print(seed, kind, result["seconds"], result["accuracy"], flush=True)


if __name__ == "__main__":
    main()
