"""Run a bounded curriculum, checkpointing the model and sampler together."""
import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import time

from filelock import FileLock
import torch

from data_pipeline.continual import Curriculum
from data_pipeline.omni_fetch import checksum
from data_pipeline.spatial import spatial_batch, voxels
from model_core.continual import Continual, overlap
from train.adaptive import block, develop, optimize, probabilities
from train.omni import log, save


def schedule(progress, losses, meta):
    base = dict(scene=3, instruction=2, av=1, language=3, speech=1, video=1, replay=1,
                articles=5, multilingual=3, reading=2, spatial=2)
    if progress >= .25:
        base.update(language=1, articles=1, multilingual=7, reading=4, instruction=3)
    return probabilities(losses, meta["initial"], meta["best"], base)


@torch.no_grad()
def evaluate(model, data):
    costs = develop(model, data, "cuda")
    model.eval()
    text, _, truth = spatial_batch(data.spatial[1], "cuda")
    scores = model.construct(text).split((3, 2, 7, 7, 7), -1)
    generated = voxels(torch.stack([s.argmax(1) for s in scores], 1))
    costs["spatial"] = 1-overlap(generated, truth).mean().item()
    model.train()
    return costs


def load(args, rng):
    path = args.run/"latest.pt" if args.resume else args.init
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    if not meta.get("adaptive") or bool(meta.get("continual")) != args.resume:
        raise ValueError("Initialize from AdaptiveOmni or resume an existing continual run")
    for name, digest in (meta["hashes"] | meta["extra"]).items():
        folder = args.data.parent/"next-data" if name in ("instructions.npz", "paired.npz") else args.data
        if checksum(folder/name) != digest:
            raise ValueError(f"Changed corpus: {name}")
    digest = checksum(args.data.parent/"knowledge/examples.npz")
    model = Continual(meta["width"], meta["layers"])
    if args.resume:
        if meta["knowledge"] != digest:
            raise ValueError("Changed knowledge corpus")
        model.load_state_dict(state["model"])
    else:
        missing, extra = model.load_state_dict(state["model"], strict=False)
        if extra or any(k.split(".")[0] not in ("builder", "volume", "prompt_gate") for k in missing):
            raise ValueError("Unexpected adaptive checkpoint keys")
        meta.update(continual=1, knowledge=digest, parent=state["step"], pending=[],
                    duration=args.hours*3600, best_score=1., best_step=0)
    model.cuda()
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for name, p in params if
                           (name.split(".")[0] in ("builder", "volume", "prompt_gate")) == new],
                   lr=lr) for new, lr in [(False, 2e-5), (True, 4e-4)]]
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    if args.resume:
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["sampler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    return model, opt, meta, state["step"] if args.resume else 0, state["seconds"] if args.resume else 0.


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(195)
    rng = random.Random(195)
    root = args.run
    if not args.resume and (root/"progress.jsonl").exists():
        raise FileExistsError("Use --resume or a new run")
    model, opt, meta, step, elapsed = load(args, rng)
    data = Curriculum(args.data, meta["history"])
    if not args.resume:
        costs = evaluate(model, data)
        meta.update(initial=costs, best=costs.copy())
        meta["weights"] = schedule(0, costs, meta)
        for name in ("initial.pt", "best.pt", "latest.pt"):
            save(root, model, opt, rng, meta, step, elapsed, name)
    start = time.monotonic()-elapsed
    end = time.time()+meta["duration"]-elapsed
    log(root, "start", step=step, parent=meta["parent"], initial=meta["initial"],
        target_utc=datetime.fromtimestamp(end, timezone.utc).isoformat(),
        parameters=sum(p.numel() for p in model.parameters()),
        counts={k:list(map(len,v)) for k,v in (data.extended | {"spatial":data.spatial}).items()})
    losses = {}
    while time.monotonic()-start < meta["duration"] and not (root/"STOP").exists():
        if not meta["pending"]:
            meta["pending"] = block(rng, meta["weights"])
        kind = meta["pending"].pop()
        losses.setdefault(kind, []).append(optimize(model, data, opt, rng, kind))
        step += 1
        if step % 100 == 0 or step in (1, 28):
            log(root, "updates", step=step, seconds=time.monotonic()-start,
                loss={k:sum(v)/len(v) for k,v in losses.items()},
                peak_mib=torch.cuda.max_memory_allocated()//2**20)
            losses.clear()
        if step % 500 == 0 or step == 28:
            costs = evaluate(model, data)
            elapsed = time.monotonic()-start
            meta["weights"] = schedule(elapsed/meta["duration"], costs, meta)
            score = sum(v/max(meta["initial"][k], 1e-6) for k,v in costs.items())/len(costs)
            meta["best"] = {k:min(v,meta["best"][k]) for k,v in costs.items()}
            if score < meta["best_score"]:
                meta.update(best_score=score, best_step=step)
                save(root, model, opt, rng, meta, step, elapsed, "best.pt")
            save(root, model, opt, rng, meta, step, elapsed)
            log(root, "checkpoint", step=step, dev=costs, score=score,
                best_step=meta["best_step"], weights=meta["weights"], seconds=elapsed)
    elapsed = time.monotonic()-start
    save(root, model, opt, rng, meta, step, elapsed)
    log(root, "complete" if elapsed >= meta["duration"] else "stopped", step=step, seconds=elapsed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("train/runs/continual"))
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    p.add_argument("--hours", type=float, default=10)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--init", type=Path)
    a = p.parse_args()
    if not 0 < a.hours <= 240:
        p.error("Invalid time budget")
    a.run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.run/"writer.lock"), timeout=0):
        if os.name == "nt" and not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise OSError("Could not inhibit idle sleep")
        try:
            run(a)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
