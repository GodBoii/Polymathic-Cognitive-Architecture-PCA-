"""Run with python -m train.unified. Every step trains both directions."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from data_pipeline.unified_pairs import decode, describe_fields, digits, field_views, fingerprint, manifest, tokens
from model_core.config import ModelConfig
from model_core.unified import Geometry, UnifiedPCA


def config(steps=1, width=64):
    return ModelConfig(architecture_kind="multimodal_pca", vocab_size=260,
                       d_model=width, n_layers=2, n_heads=4, n_kv_heads=2,
                       ffn_dim=width * 2, max_seq_len=256,
                       imagination_num_latents=8, imagination_steps=steps,
                       image_patch_size=2, video_patch_size=2, audio_patch_size=32)


def fields(text):
    """Optional explicit two-field schema. Neither prompt contains a target."""
    from torch.nn.utils.rnn import pad_sequence

    rows = [decode(x).split(" ") for x in text]
    if any(len(row) != 2 or not all(row) for row in rows):
        raise ValueError("Expected two space-separated caption fields")
    return [pad_sequence([tokens(value) for value in column], batch_first=True,
                         padding_value=3).to(text.device) for column in zip(*rows)]


def objective(model, batch, step, paired=False):
    text = batch["text"]
    media = {k: v for k, v in batch.items() if k != "text"}
    losses = model({"text": text, "mask": text.ne(3)}, media)
    # Round robin keeps each input independently useful.
    key = list(media)[step % len(media)]
    if paired:
        parts = fields(text)
        target = torch.nn.utils.rnn.pad_sequence(
            [row for part in parts for row in part], batch_first=True, padding_value=3)
        prompts = torch.stack([tokens("0"), tokens("1")]).to(text.device)
        views = field_views(media[key]) if model.color_shape else [media[key]] * 2
        sources = {key: torch.cat(views),
                   "text": prompts.repeat_interleave(len(text), 0)}
        losses.update(model(sources, {"text": target}))
    else:
        losses.update(model({key: media[key]}, {"text": text}))
    return losses["text"] + 4 * sum(v for k, v in losses.items() if k != "text")


@torch.no_grad()
def evaluate(model, data, batch_size, paired=False):
    model.eval()
    n = len(data["text"])
    totals = {}
    for i in range(0, n, batch_size):
        ix = torch.arange(i, min(n, i + batch_size))
        alt = (ix + n // 2) % n
        text = data["text"][ix]
        expected = [decode(row) for row in text]
        keys = [k for k in data if k != "text"]
        pred = model.generate({"text": text, "mask": text.ne(3)}, keys)
        for key in keys:
            y = data[key]
            if paired:
                actual = describe_fields(model, {key: y[ix]}, data["text"].size(1))
            else:
                captions = model.generate({key: y[ix]}, ["text"], data["text"].size(1))["text"]
                actual = [decode(row) for row in captions]
            for suffix, j in (("", ix), ("_shifted", alt)):
                labels = expected if not suffix else [decode(row) for row in data["text"][j]]
                hits = sum(a == b for a, b in zip(actual, labels))
                mse = (pred[key] - y[j]).square().flatten(1).mean(1).sum().item()
                for name, value in (("exact", hits), ("mse", mse)):
                    metric = f"{key}_{name}{suffix}"
                    totals[metric] = totals.get(metric, 0) + value
    model.train()
    return {k: round(v / n, 7) for k, v in totals.items()}


def save(run, model, optimizer, step, settings):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 cpu=torch.get_rng_state(), step=step, settings=settings)
    if settings["device"] == "cuda":
        state["gpu"] = torch.cuda.get_rng_state()
    temporary = run / "latest.tmp"
    torch.save(state, temporary)
    temporary.replace(run / "latest.pt")


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    g = Geometry(side=args.side)
    splits = manifest(args.manifest, g) if args.manifest else digits(g, args.av)
    color_shape = getattr(args, "color_shape", False)
    if color_shape and set(splits[0]) != {"text", "image"}:
        raise ValueError("Color and shape require only images with two-field captions")
    paired = getattr(args, "fields", False) or color_shape
    if paired:
        for split in splits:
            fields(split["text"])
    cfg = config(args.refine, args.width)
    settings = dict(config=asdict(cfg), geometry=asdict(g), data=fingerprint(splits),
                    seed=args.seed, batch=args.batch, lr=args.lr, device=args.device,
                    threads=args.threads, modalities=list(splits[0]))
    if paired:
        settings["fields"] = True
    if color_shape:
        settings["color_shape"] = True
    train_data, val = [{k: v.to(args.device) for k, v in s.items()} for s in splits]
    model = UnifiedPCA(cfg, g).to(args.device)
    model.color_shape = color_shape
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "latest.pt"
    step = 0
    if args.resume or args.init:
        state = torch.load(args.init or checkpoint, map_location="cpu", weights_only=True)
        for k in (settings.keys() | state["settings"].keys() if args.resume else ("config", "geometry")):
            if settings.get(k) != state["settings"].get(k):
                raise ValueError(f"Incompatible checkpoint: {k}")
        model.load_state_dict(state["model"])
        if args.resume:
            opt.load_state_dict(state["optimizer"])
            step = state["step"]
            torch.set_rng_state(state["cpu"])
            if args.device == "cuda":
                torch.cuda.set_rng_state(state["gpu"])
    if not args.resume and (checkpoint.exists() or (run / "metrics.jsonl").exists()):
        raise FileExistsError("Use --resume or a new run directory")
    print(json.dumps(dict(parameters=sum(x.numel() for x in model.parameters()),
                          start=step, settings=settings)), flush=True)
    stop = step + args.steps
    while args.forever or step < stop:
        ix = torch.randint(len(train_data["text"]), (args.batch,))
        batch = {k: v[ix] for k, v in train_data.items()}
        opt.zero_grad(set_to_none=True)
        loss = objective(model, batch, step, paired)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % args.every == 0 or (not args.forever and step == stop):
            save(run, model, opt, step, settings)
            metrics = dict(step=step, loss=loss.item(), **evaluate(model, val, args.batch, paired))
            line = json.dumps(metrics, allow_nan=False)
            with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
                print(line, file=f)
            print(line, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path)
    source.add_argument("--av", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--init", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--forever", action="store_true")
    p.add_argument("--fields", action="store_true", help="Predict two space-separated fields independently")
    p.add_argument("--color-shape", action="store_true", help="Use separate color and shape views for single-ink images")
    p.add_argument("--lr", type=float, default=0.002)
    for name, default in dict(steps=500, every=100, batch=32, threads=2, seed=42,
                              refine=1, side=8, width=64).items():
        p.add_argument("--" + name, type=int, default=default)
    args = p.parse_args()
    if min(args.steps, args.every, args.batch, args.threads, args.width) < 1 or not 0 < args.lr < 1:
        p.error("Expected positive sizes and 0 < lr < 1")
    train(args)


if __name__ == "__main__":
    main()
