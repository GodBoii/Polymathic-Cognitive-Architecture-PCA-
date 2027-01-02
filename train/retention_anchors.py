"""Preserve accepted response distributions on training examples only."""
import random

import torch
from torch.nn import functional as F

from train.focused import contextual_batch


def response_logits(core, ids, labels):
    starts = labels.ne(-100).long().argmax(1)+1
    prefix = ids[:, :int(starts.max())]
    prompt = prefix.masked_fill(torch.arange(prefix.size(1), device=ids.device) >= starts[:, None], 3)
    scores = core.piece_logits(ids[:, :-1], core.question_memory(prompt))
    return scores[labels.ne(-100)].float()


def divergence(scores, reference):
    return F.kl_div(scores.log_softmax(-1), reference, reduction="batchmean")


class Anchors:
    """Cache a small rotating set of teacher distributions without a second GPU model."""

    @torch.no_grad()
    def __init__(self, model, lessons, sp, target, cycle):
        rng = random.Random(cycle + 6201)
        self.rows = []
        core = model.core
        core.eval()
        try:
            for name, pool in lessons.pool.items():
                if name == target or name in ("science", "web_facts"):
                    continue
                samples = rng.sample(pool[2], min(24, len(pool[2])))
                for i in range(0, len(samples), 4):
                    x, y = contextual_batch(sp, samples[i:i+4], "cuda")
                    ref = response_logits(core, x, y).softmax(-1)
                    self.rows.append((x, y, ref))
            rng.shuffle(self.rows)
        finally:
            core.train()
            core.objects.backbone.eval()

    def penalty(self, core, index):
        x, y, ref = self.rows[index % len(self.rows)]
        # Match evaluation-mode activations without disabling gradient flow.
        core.eval()
        try:
            return divergence(response_logits(core, x, y), ref)
        finally:
            core.train()
            core.objects.backbone.eval()
