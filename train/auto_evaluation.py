"""Matched evaluations and promotion policy. Reporting sets stay outside this loop."""
import math
import random

import numpy as np

import torch
from torch.nn import functional as F

from model_core.workspace import decision
from train.focused import contextual_batch, masked_batch
from train.joint import mix, shortlist
from train.language import answers
from train.foundation_tasks import language_loss


def weakness(scores, recent):
    # Normalize loss to keep long responses from crowding out short-answer skills.
    def priority(name):
        s = scores[name]
        error = 1 - s["accuracy"]
        loss = s["loss"] / (1 + s["loss"])
        return .7*error + .3*loss - .22*recent.count(name)
    return max(sorted(scores), key=priority)


def gate(before, after, target):
    """Require a measurable gain on the targeted skill and protect other skills."""
    if before.keys() != after.keys() or target not in before:
        raise ValueError("Incompatible score sets")
    for name in before:
        a, b = before[name], after[name]
        if not all(math.isfinite(v) for v in (*a.values(), *b.values())):
            return False, "nonfinite metric"
        if b["accuracy"] < a["accuracy"] - .08:
            return False, f"{name} accuracy regression"
        if b["loss"] > a["loss"]*1.08 + .025:
            return False, f"{name} loss regression"
    a, b = before[target], after[target]
    if b["accuracy"] < a["accuracy"]:
        return False, "target accuracy regression"
    if b["accuracy"] == a["accuracy"] and b["loss"] > a["loss"]*.99:
        return False, "no clear target gain"
    mean_change = sum((after[n]["loss"] - before[n]["loss"])/(before[n]["loss"]+.1)
                      for n in before)/len(before)
    if mean_change > .005:
        return False, "mean relative loss rose"
    return True, "passed"


def score_batch(core, ids, labels):
    starts = labels.ne(-100).long().argmax(1)+1
    prompt = ids[:, :int(starts.max())]
    prompt = prompt.masked_fill(torch.arange(prompt.size(1), device=ids.device) >= starts[:, None], 3)
    logits = core.piece_logits(ids[:, :-1], core.question_memory(prompt))
    costs = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    hits = (logits.argmax(2).eq(labels) | labels.eq(-100)).all(1)
    return torch.stack((hits.float(), costs.sum(1)/labels.ne(-100).sum(1)), 1)


def summarize(parts):
    result = torch.cat(parts)
    accuracy, loss = result.mean(0).tolist()
    return dict(accuracy=accuracy, loss=loss, n=len(result))


def retention(model, tasks, cycle, split):
    """Use original development splits with fixed seeds within each comparison."""
    rng = random.Random(476 + cycle*17 + split)
    def indices(size):
        start = split*(size//2)
        return rng.sample(range(start,start+size//2), 24)

    results = {}
    for name, group in (("reading", "reading"), ("instruction", "instruction")):
        pool = tasks.media.extended[group][1]
        selected = [pool[i] for i in indices(len(pool))]
        results[name] = summarize([score_batch(model.core, *tasks.media.extra(group, selected[i:i+4], "cuda"))
                                   for i in range(0, len(selected), 4)])
    half = len(tasks.dev)//2
    positions = rng.sample(range(split*half, (split+1)*half), min(96,half))
    rows = [tasks.dev[i] for i in positions]
    correct = invalid = total = 0
    for i in range(0, len(rows), 6):
        mixed = mix(rows, i, 6, 6)
        (trace, pairs, _, valid), gold, positive = answers(model, tasks.sp, mixed, tasks.scale)
        winner, confidence = decision(trace, model.validation_power)
        hits = shortlist(gold, pairs, valid).gather(1, winner[:, None]).flatten()
        correct += int(hits.sum())
        invalid += int(((confidence >= model.threshold) & ~positive).sum())
        total += int((~positive).sum())
    results["spans"] = dict(accuracy=correct/len(rows), loss=invalid/max(1,total), n=len(rows),
                            wrong=invalid, mismatched=total)

    pool = tasks.media.extended["scene"][1]
    selected = rng.sample(pool[split::2], 32)
    images = []
    for i in range(0, 32, 8):
        x, _, caption = tasks.media.extra("scene", selected[i:i+8], "cuda")
        z = model.core.encode(text=caption, mask=caption.ne(3))
        rendered = model.image(model.core.high_resolution(z), z)
        errors = (rendered-x).abs().flatten(1).mean(1)
        wrong = (rendered-x.roll(1, 0)).abs().flatten(1).mean(1)
        images.append(torch.stack(((errors < wrong).float(), errors), 1))
    results["image"] = summarize(images)
    av = tasks.media.extended["av"][1]
    ix = rng.sample(av[split::2], 16)
    wave, frames, labels, _, _ = tasks.media.extra("av", ix, "cuda")
    mixed = model.core.combine(model.core.joint_state(wave, frames))
    logits = model.core.word(mixed.mean(1))
    results["av"] = dict(accuracy=float(logits.argmax(1).eq(labels).float().mean()),
                         loss=float(F.cross_entropy(logits, labels)), n=len(ix))
    stream = tasks.streams.streams["simple"]["dev"]
    half = len(stream)//2
    offsets = rng.sample(range(split*half, (split+1)*half-128), 8)
    text = torch.tensor(np.stack([stream[i:i+129] for i in offsets]).astype(np.int64), device="cuda")
    results["language"] = dict(accuracy=0., loss=float(language_loss(model.core, text, False)), n=8)
    return results


@torch.inference_mode()
def evaluate(model, tasks, lessons, cycle, split, direct_dev):
    model.eval()
    try:
        result = {}
        for name, rows in lessons.probes(cycle, split).items():
            result[name] = summarize([score_batch(model.core, *contextual_batch(tasks.sp, rows[i:i+8], "cuda"))
                                      for i in range(0, len(rows), 8)])
        ids, starts = direct_dev
        pool = range(split, len(ids), 2)
        indices = random.Random(157+cycle).sample(pool, 32)
        result["facts"] = summarize([score_batch(model.core, *masked_batch(ids[ix], starts[ix], "cuda"))
                                     for ix in (indices[i:i+8] for i in range(0,32,8))])
        result.update(retention(model, tasks, cycle, split))
        if hasattr(model.workspace, "factual"):
            from train.factual_memory import retention as memory_retention
            if lessons.retained:
                pool = lessons.retained[split::2]
                sample = random.Random(371+cycle).sample(pool, min(len(pool), 48))
                if sample:
                    result["memory"] = memory_retention(model.workspace, sample)
        return result
    finally:
        model.train()
        model.core.objects.backbone.eval()
