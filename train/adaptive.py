"""Mixed training with scheduling driven by separate development examples."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import random
import time

from filelock import FileLock
import torch

from data_pipeline.adaptive import Expanded
from data_pipeline.omni_fetch import checksum
from model_core.adaptive import AdaptiveOmni
from train.omni import log, save


BASE = {"scene": 3, "instruction": 2, "av": 2, "language": 1,
        "speech": 1, "video": 1, "replay": 1}


def probabilities(losses, initial, best, base=BASE):
    # Floor all tasks at half their base weight. Increase weight on plateaus and regressions.
    weights = base.copy()
    for key, value in losses.items():
        ratio = value / max(initial[key], 1e-6)
        drift = max(0., value/max(best[key], 1e-6) - 1)
        factor = min(2., max(.5, ratio + 2*drift))
        weights[key] *= factor
    return {k: v / sum(weights.values()) for k, v in weights.items()}


def block(rng, weights):
    # One minimum visit each round, followed by 17 weighted visits.
    tasks = list(weights) + rng.choices(list(weights), weights=list(weights.values()), k=17)
    rng.shuffle(tasks)
    return tasks


@torch.no_grad()
def develop(model, data, device):
    model.eval()
    result = {}
    for kind, splits in data.extended.items():
        indices = random.Random(41).sample(splits[1], min(48, len(splits[1])))
        costs = []
        for i in range(0, len(indices), 8):
            batch = data.extra(kind, indices[i:i+8], device)
            if kind == "av":
                wave, frames, labels, _, _ = batch
                z = model.combine(model.joint_state(wave, frames))
                loss = torch.nn.functional.cross_entropy(model.word(z.mean(1)), labels)
            elif kind == "scene":
                image, boxes, _ = batch
                _, logits, pred, _, _ = model.detect(image)
                from model_core.omni import assign
                from model_core.adaptive import giou
                truth = assign(logits, pred, boxes)
                valid = truth[:, :, 0].ne(0)
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), truth[:, :, 0].long())
                loss += ((1-giou(pred, truth[:, :, 1:])) * valid).sum() / valid.sum().clamp_min(1)
            else:
                loss = model.task(kind, batch)["answer"]
            costs.append(loss.item())
        result[kind] = sum(costs)/len(costs)
        if not math.isfinite(result[kind]):
            raise FloatingPointError(kind)
    model.train()
    return result


def optimize(model, data, opt, rng, kind):
    opt.zero_grad(set_to_none=True)
    inputs = data.sample(kind, rng, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        terms = model.task(kind, inputs)
        if kind == "replay":
            terms, memory = terms
        loss = sum(terms.values())
    if not torch.isfinite(loss):
        raise FloatingPointError(kind)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    if kind == "replay":
        model.remember(*memory)
    return loss.item()


def train(a):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = random.Random(42)
    root = a.run
    if not a.resume and (root / "progress.jsonl").exists():
        raise FileExistsError("Use a fresh run or --resume")
    state = torch.load(root/"latest.pt" if a.resume else a.init, map_location="cpu", weights_only=True)
    meta = state["meta"]
    if bool(meta.get("adaptive")) != a.resume:
        raise ValueError("Expected Omni for init or AdaptiveOmni for resume")
    model = AdaptiveOmni(meta["width"], meta["layers"])
    if a.resume:
        model.load_state_dict(state["model"])
    else:
        missing, extra = model.load_state_dict(state["model"], strict=False)
        if extra or any(k.split(".")[0] not in ("regions", "generator", "modality", "fuse",
                                                "synchrony", "word") for k in missing):
            raise ValueError("Omni weight mismatch")
        meta.update(adaptive=1, parent=state["step"], inherited=sorted(state["model"]),
                    pending=[], best_score=1., best_step=0)
    for name, sha in meta["hashes"].items():
        if checksum(a.data/name) != sha:
            raise ValueError(f"Changed data {name}")
    additions = {p.name: checksum(p) for p in (a.data/"scenes-08.npz", a.data/"scenes-09.npz",
                 a.data.parent/"next-data/instructions.npz", a.data.parent/"next-data/paired.npz")}
    if a.resume and meta["extra"] != additions:
        raise ValueError("New corpus changed")
    meta["extra"] = additions
    data = Expanded(a.data, meta["history"])
    model.cuda()
    old = set(meta["inherited"])
    groups = [dict(params=[p for k, p in model.named_parameters() if p.requires_grad and (k in old) == flag],
                   lr=lr) for flag, lr in ((True, 2e-5), (False, 4e-4))]
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    step, seconds = 0, 0.
    if a.resume:
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["sampler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        step, seconds = state["step"], state["seconds"]
    del state
    if not a.resume:
        start = develop(model, data, "cuda")
        meta.update(initial=start, best=start.copy(), weights=probabilities(start, start, start))
        save(root, model, opt, rng, meta, step, seconds, "initial.pt")
        save(root, model, opt, rng, meta, step, seconds, "best.pt")
    log(root, "start", step=step, seconds=seconds, parent=meta["parent"],
        counts={k:list(map(len, v)) for k,v in data.extended.items()},
        initial=meta["initial"], parameters=sum(p.numel() for p in model.parameters()))
    totals = defaultdict(list)
    while True:
        if (root/"STOP").exists():
            save(root, model, opt, rng, meta, step, seconds)
            log(root, "stopped", step=step, seconds=seconds)
            return
        if not meta["pending"]:
            meta["pending"] = block(rng, meta["weights"])
        kind = meta["pending"].pop()
        started = time.monotonic()
        totals[kind].append(optimize(model, data, opt, rng, kind))
        torch.cuda.synchronize()
        seconds += min(time.monotonic()-started, 5.)
        step += 1
        if step % 100 == 0 or step == 24:
            log(root, "updates", step=step, seconds=seconds, peak=torch.cuda.max_memory_allocated()//2**20,
                batches={k:len(v) for k,v in totals.items()},
                loss={k:sum(v)/len(v) for k,v in totals.items()})
            totals.clear()
        if step % 250 == 0 or step == 24:
            dev = develop(model, data, "cuda")
            meta["weights"] = probabilities(dev, meta["initial"], meta["best"])
            score = sum(v / meta["initial"][k] for k, v in dev.items())/len(dev)
            meta["best"] = {k:min(v,meta["best"][k]) for k,v in dev.items()}
            if score < meta["best_score"]:
                meta.update(best_score=score, best_step=step)
                save(root, model, opt, rng, meta, step, seconds, "best.pt")
            save(root, model, opt, rng, meta, step, seconds)
            log(root, "checkpoint", step=step, seconds=seconds, dev=dev, score=score,
                weights=meta["weights"], best_step=meta["best_step"])
        if a.pause:
            time.sleep(a.pause)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("train/runs/adaptive"))
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", type=Path)
    g.add_argument("--resume", action="store_true")
    p.add_argument("--pause", type=float, default=0.)
    args = p.parse_args()
    if not 0 <= args.pause <= 60:
        p.error("Pause must be in [0,60]")
    args.run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run/"writer.lock"), timeout=0):
        train(args)
