"""Timed continuous training with a recoverable four-modality checkpoint."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import time

from filelock import FileLock
import torch

from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.omni import Omni
from train.studio import validate


SCHEDULE = ("scene", "speech", "language", "scene", "video", "replay", "language", "scene")
SIZES = dict(scene=8, speech=16, language=16, video=8, replay=4)


def log(root, event, **info):
    line = json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **info), allow_nan=False)
    with (root / "progress.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)
    if event != "updates":
        print(line, flush=True)


def save(root, model, optimizer, rng, meta, step, seconds, name="latest.pt"):
    if shutil.disk_usage(root).free < 1024**3:
        raise OSError("Low disk space. Previous checkpoint retained.")
    path = root / name
    tmp = path.with_suffix(".tmp")
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), meta=meta, step=step,
                 seconds=seconds, sampler=rng.getstate(), cpu=torch.get_rng_state(),
                 gpu=torch.cuda.get_rng_state())
    torch.save(state, tmp)
    for attempt in range(12):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.25)


@torch.no_grad()
def check(model, data):
    model.eval()
    rng = random.Random(1234)
    scores = {}
    for kind in ("scene", "language", "video", "speech"):
        batch = data.batch(kind, SIZES[kind], rng, "cuda", test=True)
        losses = model.task(kind, batch)
        scores[kind] = {name: round(cost.item(), 6) for name, cost in losses.items()}
    scores["anchor"] = validate(model, data.old, "cuda", range(16))
    model.train()
    return scores


def update(model, optimizer, rng, data, kind):
    optimizer.zero_grad(set_to_none=True)
    batch = data.batch(kind, SIZES[kind], rng, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.task(kind, batch)
        if kind == "replay":
            result, memory = result
        loss = sum(result.values())
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss in {kind}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    if kind == "replay":
        model.remember(*memory)
    return loss.item()


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires CUDA BF16")
    root = args.run
    latest = root / "latest.pt"
    if latest.exists() != args.resume:
        raise ValueError("Use a new directory or --resume")
    state = torch.load(latest if args.resume else args.init, weights_only=True, map_location="cpu")
    files = ["speech.npz", "actions.npz", "language.npz", "pieces.model"] + [
        f"scenes-{i:02}.npz" for i in range(args.shards)]
    hashes = {file: checksum(args.data / file) for file in files}
    if args.resume:
        meta = state["meta"]
        if meta["hashes"] != hashes or tuple(meta["schedule"]) != SCHEDULE or meta["sizes"] != SIZES:
            raise ValueError("Data or schedule changed since the last checkpoint")
    else:
        meta = dict(history=state["history"], width=state["settings"]["width"],
                    layers=state["settings"]["layers"], origin=state["step"], hashes=hashes,
                    sizes=SIZES, schedule=SCHEDULE)
    data = Corpus(args.data, meta["history"], args.shards)
    model = Omni(meta["width"], meta["layers"], pretrained=not args.resume)
    if args.resume:
        model.load_state_dict(state["model"])
    else:
        # Require every existing weight and buffer. New modules use separate learning rates.
        legacy = {k for k in model.state_dict() if k.split(".")[0] not in
                  {"objects", "up", "pieces", "speech", "speech_class", "sound", "motion",
                   "motion_project", "action", "temporal", "window"}}
        if legacy != set(state["model"]):
            raise ValueError("Incompatible Studio initialization")
        model.load_state_dict(state["model"], strict=False)
        meta["legacy"] = sorted(legacy)
    model.cuda()
    legacy = set(meta["legacy"])
    groups = [dict(params=[p for k, p in model.named_parameters() if p.requires_grad and (k in legacy) == old],
                   lr=lr) for old, lr in ((True, 0.000025), (False, 0.00045))]
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    step, seconds = 0, 0.
    if args.resume:
        step, seconds = state["step"], state["seconds"]
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["sampler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    del state
    if not args.resume:
        save(root, model, opt, rng, meta, step, seconds, "initial.pt")
    log(root, "start", pid=os.getpid(), origin=meta["origin"], step=step, seconds=seconds,
        counts=data.counts(), parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), metrics=check(model, data))
    totals = defaultdict(list)
    reached = seconds >= args.seconds
    while args.forever or not reached:
        if (root / "STOP").exists():
            save(root, model, opt, rng, meta, step, seconds)
            log(root, "stopped", step=step, seconds=seconds)
            return
        start = time.monotonic()
        kind = SCHEDULE[step % len(SCHEDULE)]
        totals[kind].append(update(model, opt, rng, data, kind))
        torch.cuda.synchronize()
        # No sleep or validation time credited. Cap anomalous gaps (suspend or contention).
        seconds += min(5., time.monotonic() - start)
        step += 1
        milestone = not reached and seconds >= args.seconds
        reached = seconds >= args.seconds
        if step % 100 == 0 or milestone or step == 8:
            log(root, "updates", step=step, seconds=seconds,
                averages={k: round(sum(v)/len(v), 6) for k, v in totals.items()},
                peak_mib=torch.cuda.max_memory_allocated() // 2**20)
            totals.clear()
        if step % 500 == 0 or milestone or step == 8:
            save(root, model, opt, rng, meta, step, seconds)
            if milestone:
                save(root, model, opt, rng, meta, step, seconds, "timed.pt")
            log(root, "milestone" if milestone else "checkpoint", step=step, seconds=seconds,
                metrics=check(model, data))
        if args.pause:
            time.sleep(args.pause)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init", type=Path)
    mode.add_argument("--resume", action="store_true")
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--seconds", type=float, default=3600)
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--forever", action="store_true")
    args = p.parse_args()
    if not (0 < args.seconds < float("inf") and 0 <= args.pause <= 60 and 0 < args.shards <= 40):
        p.error("Invalid run duration, pause or shard count")
    args.run.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.run / "writer.lock"), timeout=0):
        train(args)
