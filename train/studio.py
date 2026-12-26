"""Single-writer mixed-precision training on a growing local corpus."""
import argparse
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
from filelock import FileLock

from data_pipeline.art_stream import ArtStream
from model_core.studio import StudioPCA


@torch.no_grad()
def validate(model, stream, device, indices):
    model.eval()
    image, text, prefix, target, ids = stream.batch(indices, device, validation=True)
    visual = model.encode(image=image)
    language = model.encode(text=text, mask=text.ne(3))
    prose = model.encode(text=prefix, mask=prefix.ne(3))
    recalled = model.retrieve(visual, ids)
    pred = model.media(language, "image")
    similarities = model.features(visual) @ model.features(language).T
    result = dict(n=len(ids), caption=model.language(recalled, text).item(),
                  bypass=model.language(visual, text).item(),
                  shifted=model.language(recalled.roll(1, 0), text).item(),
                  prose=model.language(prose, target).item(),
                  image=(pred - image).square().mean().item(),
                  image_shifted=(pred - image.roll(1, 0)).square().mean().item(),
                  codec=(model.flow.expand(model.flow.compress(image)) - image).abs().mean().item(),
                  retrieval_hits=int((similarities.argmax(1) == torch.arange(len(ids), device=device)).sum()))
    model.train()
    return result


def domains(model, stream, device):
    counts = Counter(stream.domains[x[-1]] for x in stream.train)
    results = {}
    for domain in sorted(counts):
        indices = [i for i, x in enumerate(stream.val) if stream.domains[x[-1]] == domain]
        stats = validate(model, stream, device, indices[:16]) if len(indices) > 1 else {}
        if domain == "photos":
            stats.pop("prose", None)
        results[domain] = dict(train=counts[domain], val=len(indices), **stats)
    return results


def update(model, opt, stream, rng, settings):
    device = settings["device"]
    opt.zero_grad(set_to_none=True)
    pending = []
    losses = []
    for _ in range(settings["accum"]):
        if stream.enrich:
            from data_pipeline.grounding import choose_batch, supervision
            indices = choose_batch(stream, settings["batch"], rng)
        else:
            indices = rng.sample(range(len(stream.train)), settings["batch"])
        batch = stream.batch(indices, device, rng=rng)
        if stream.enrich:
            batch += supervision(stream, indices, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=settings["bf16"]):
            loss, _, memory = model(*batch)
        losses.append(loss.detach())
        (loss / settings["accum"]).backward()
        pending.append(memory)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    for item in pending:
        model.remember(*item)
    return torch.stack(losses).mean().item()


def checkpoint(run, model, opt, rng, stream, settings, step, anchor):
    if shutil.disk_usage(run).free < 1024**3:
        raise OSError("Less than 1 GiB free. Previous checkpoint retained.")
    state = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                 history=stream.history, settings=settings, anchor=anchor,
                 sampler=rng.getstate(), cpu=torch.get_rng_state())
    if settings["device"] == "cuda":
        state["cuda"] = torch.cuda.get_rng_state()
    tmp = run / "latest.tmp"
    torch.save(state, tmp)
    for attempt in range(10):
        try:
            tmp.replace(run / "latest.pt")
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.3)


def report(run, **entry):
    line = json.dumps(entry, allow_nan=False)
    path = run / "metrics.jsonl"
    if path.exists() and path.stat().st_size > 4_000_000:
        path.replace(run / "previous.jsonl")
    with path.open("a", encoding="utf8") as f:
        print(line, file=f)
    if entry["event"] not in ("checkpoint", "domains"):
        print(line, flush=True)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    run, device = args.run, args.device
    settings = dict(device=device, bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
                    batch=args.batch, accum=args.accum, width=args.width, layers=args.layers,
                    lr=args.lr, version=1)
    latest = run / "latest.pt"
    if latest.exists() != args.resume:
        raise ValueError("Choose an unused run or --resume an existing one")
    state = torch.load(latest, map_location="cpu", weights_only=True) if args.resume else {}
    if state.get("settings", {}).get("grounding"):
        settings["grounding"] = 1
    if state.get("settings", settings) != settings:
        raise ValueError("Resume settings differ")
    if getattr(args, "grounded", False):
        settings["grounding"] = 1
    stream = ArtStream(args.inbox, state.get("history"), enrich=bool(settings.get("grounding")))
    stream.poll()
    if len(stream.train) < args.batch or len(stream.val) < 2:
        raise ValueError("Need one training batch and two held-out images")
    anchor = state.get("anchor", min(16, len(stream.val)))
    model = StudioPCA(args.width, args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    step = state.get("step", 0)
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["sampler"])
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
    del state
    report(run, event="start", step=step, pid=os.getpid(), settings=settings, anchor=anchor,
           parameters=sum(p.numel() for p in model.parameters()), train=len(stream.train),
           val=len(stream.val), initial=validate(model, stream, device, range(anchor)))
    report(run, event="domains", step=step, scores=domains(model, stream, device))
    end = step + args.steps
    while args.forever or step < end:
        if (run / "STOP").exists():
            checkpoint(run, model, opt, rng, stream, settings, step, anchor)
            report(run, event="stopped", step=step)
            break
        if step % args.every == 0:
            added = stream.poll()
            if added:
                report(run, event="ingested", shards=added, step=step, train=len(stream.train), val=len(stream.val))
        started = time.monotonic()
        loss = update(model, opt, stream, rng, settings)
        step += 1
        elapsed = time.monotonic() - started
        if step % args.every == 0 or (not args.forever and step == end):
            old = validate(model, stream, device, range(anchor))
            recent = validate(model, stream, device, range(max(0, len(stream.val) - 16), len(stream.val)))
            checkpoint(run, model, opt, rng, stream, settings, step, anchor)
            peak = torch.cuda.max_memory_allocated() // 2**20 if device == "cuda" else 0
            report(run, event="domains", step=step, scores=domains(model, stream, device))
            report(run, event="checkpoint", step=step, loss=loss, anchor=old, recent=recent,
                   filled=int((model.ids >= 0).sum()), peak_mib=peak, update_seconds=elapsed,
                   train=len(stream.train), val=len(stream.val), shards=len(stream.history))
        time.sleep(max(0, args.period - elapsed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inbox", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    for key, value in dict(steps=100, every=100, accum=2, batch=8, width=384, layers=8).items():
        p.add_argument("--" + key, type=int, default=value)
    p.add_argument("--period", type=float, default=0, help="Minimum seconds per update")
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--forever", action="store_true")
    p.add_argument("--grounded", action="store_true", help="Enable persistent image-description training on this run")
    args = p.parse_args()
    if (min(args.steps, args.every, args.accum) < 1 or not 2 <= args.batch <= 512
            or not 0 < args.lr < 1 or args.period < 0):
        p.error("Invalid optimizer or schedule settings")
    args.run.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.run / "writer.lock"), timeout=0):
        train(args)


if __name__ == "__main__":
    main()
