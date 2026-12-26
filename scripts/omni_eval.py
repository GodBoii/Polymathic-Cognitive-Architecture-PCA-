"""Frozen evaluations. See research/omni.md for split and metric definitions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.omni import Omni
from scripts.grounding_audit import costs, domain_score


def load(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    meta = state["meta"]
    if meta.get("continual"):
        from model_core.continual import Continual
        model = Continual(meta["width"], meta["layers"])
    elif meta.get("adaptive"):
        from model_core.adaptive import AdaptiveOmni
        model = AdaptiveOmni(meta["width"], meta["layers"])
    else:
        model = Omni(meta["width"], meta["layers"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), meta, state["step"], state["seconds"]


def corners(x):
    return torch.cat([x[..., :2] - x[..., 2:]/2, x[..., :2] + x[..., 2:]/2], -1).clamp(0, 1)


def overlap(pred, actual):
    a, b = corners(pred).unsqueeze(2), corners(actual).unsqueeze(1)
    width = torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])
    intersection = width.clamp_min(0).prod(-1)
    union = ((a[..., 2:] - a[..., :2]).prod(-1) +
             (b[..., 2:] - b[..., :2]).prod(-1) - intersection)
    return intersection / union.clamp_min(1e-8)


def detection_counts(logits, boxes, gt):
    # Greedy, one-to-one class matches sorted by confidence. Empty predictions are allowed.
    conf, labels = logits.float().softmax(-1).max(-1)
    order = conf.argsort(1, descending=True)
    labels = labels.gather(1, order)
    iou = overlap(boxes.gather(1, order[..., None].expand(-1, -1, 4)), gt[:, :, 1:])
    truth = gt[:, :, 0].long()
    available = truth.ne(0)
    hits = 0
    for i in range(4):
        valid = available & (labels[:, i:i+1] == truth)
        score, index = (iou[:, i] * valid).max(1)
        found = score >= .5
        hits += int(found.sum())
        available &= ~(F.one_hot(index, 4).bool() & found[:, None])
    return dict(located=hits, predicted=int(labels.ne(0).sum()), annotated=int(truth.ne(0).sum()))


def batches(data, task, device, size=12):
    held = data.indices[task][1]
    for i in range(0, len(held), size):
        yield data.batch(task, size, random.Random(42), device, test=True, selected=held[i:i+size])


def scenes(model, data, device):
    totals = Counter()
    for pixels, target, caption in batches(data, "scene", device):
        z, logits, boxes, presence = model.scene(pixels)
        totals.update(detection_counts(logits, boxes, target))
        labels = target[:, :, 0].long()
        totals["images"] += len(target)
        totals["top1_present"] += int((labels == presence.argmax(1)[:, None] + 1).any(1).sum())
        totals["person_present"] += int((labels == 1).any(1).sum())
        low = F.interpolate(F.avg_pool2d(pixels, 2), scale_factor=2, mode="bilinear")
        coarse = model.objects(low)[-1]
        totals["blurred_top1"] += int((labels == coarse.argmax(1)[:, None] + 1).any(1).sum())
        totals["shifted_top1"] += int((labels == presence.roll(1, 0).argmax(1)[:, None] + 1).any(1).sum())
        totals["caption_cost"] += costs(model, z, caption).sum().item()
        totals["shift_cost"] += costs(model, z.roll(1, 0), caption).sum().item()
        context = model.encode(text=caption, mask=caption.ne(3))
        output = model.high_resolution(context)
        totals["rgb_mse"] += (output - pixels).square().mean().item() * len(pixels)
        totals["shift_mse"] += (output.roll(1, 0) - pixels).square().mean().item() * len(pixels)
    for name in ("rgb_mse", "shift_mse", "caption_cost", "shift_cost"):
        totals[name] /= totals["images"]
    return dict(totals)


def speech(model, data, device):
    total = Counter()
    prototypes = model.sound_spectrum(torch.tensor(digit_prompts(), device=device))
    for wave, label, text in batches(data, "speech", device, 32):
        spec = model.spectrum(wave)
        z = model.audio_state(spec)
        pred = model.speech_class(z.mean(1)).argmax(-1)
        total["correct"] += int(pred.eq(label).sum())
        total["n"] += len(wave)
        total["transcript_cost"] += costs(model, z, text).sum().item()
        output = model.sound_spectrum(text)
        total["spectrum_mse"] += (output - spec).square().mean().item() * len(wave)
        shifted = prototypes[(label + 1) % 10]
        total["wrong_digit_mse"] += (shifted - spec).square().mean().item() * len(wave)
    for key in ("transcript_cost", "spectrum_mse", "wrong_digit_mse"):
        total[key] /= total["n"]
    return dict(total)


def digit_prompts():
    from data_pipeline.omni_media import DIGITS
    from data_pipeline.unified_pairs import tokens
    return torch.nn.utils.rnn.pad_sequence([tokens(t) for t in DIGITS], batch_first=True,
                                           padding_value=3).tolist()


def video(model, data, device):
    frames, labels, text = next(batches(data, "video", device, 32))
    z = model.video_state(frames)
    repeated = model.video_state(frames[:, :1].expand_as(frames))
    backward = model.video_state(frames.flip(1))
    report = dict(n=len(labels))
    for name, features in (("correct", z), ("static", repeated), ("reversed", backward)):
        pred = model.action(features.mean(1)).argmax(-1)
        report[name] = int((pred == labels).sum())
        report[name + "_predictions"] = pred.tolist()
    report["actions"] = labels.tolist()
    report["order_hits"] = int(model.temporal(z.mean(1)).argmax(-1).eq(0).sum() +
                               model.temporal(backward.mean(1)).argmax(-1).eq(1).sum())
    output = model.media(model.encode(text=text, mask=text.ne(3)), "video")
    report["frame_mae"] = (output - frames).abs().mean().item()
    report["wrong_action_mae"] = (output.roll(1, 0) - frames).abs().mean().item()
    report["output_motion"] = output.diff(dim=1).abs().mean().item()
    report["actual_motion"] = frames.diff(dim=1).abs().mean().item()
    return report


def language(model, data, device):
    windows = data.text[1].unfold(0, 129, 128)
    cost = 0.
    for block in windows.split(12):
        ids = block.to(device)
        logits = model.piece_logits(ids[:, :-1]).transpose(1, 2)
        cost += F.cross_entropy(logits, ids[:, 1:], reduction="sum").item()
    return dict(tokens=128 * len(windows), nats=cost / (128 * len(windows)))


def legacy(model, data, device):
    old = data.old
    if set(model.ids.tolist()).intersection(r[-1] for r in old.val):
        raise ValueError("Contaminated legacy memory")
    scores = {}
    for domain in sorted(set(old.domains.values())):
        ix = [i for i, row in enumerate(old.val) if old.domains[row[-1]] == domain]
        scores[domain] = domain_score(model, old, ix, device, skip_shortlist=True)
    return scores


@torch.inference_mode()
def audit(path, root, out, device):
    model, meta, step, seconds = load(path, device)
    for name, digest in meta["hashes"].items():
        if checksum(root / name) != digest:
            raise ValueError(f"Changed test data: {name}")
    data = Corpus(root, meta["history"], len(meta["hashes"]) - 4)
    result = dict(origin=meta["origin"], step=step, seconds=seconds, counts=data.counts())
    for task in (speech, video, language, scenes, legacy):
        result[task.__name__] = task(model, data, device)
        print(task.__name__, json.dumps(result[task.__name__])[:500], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / f"eval-{step}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    p.add_argument("--out", type=Path, default=Path("train/runs/omni"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    audit(a.path, a.data, a.out, a.device)
