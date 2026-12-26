"""Within-domain negatives, paired decoder ranking and long description supervision."""
import torch
from torch.nn import functional as F


def calibrated_similarity(images, texts):
    """Subtract each candidate's average affinity on both sides of a gallery."""
    scores = images.float() @ texts.float().T
    return scores - scores.mean(0, keepdim=True) - scores.mean(1, keepdim=True) + scores.mean()


def competitors(caption, groups, scores):
    duplicate = caption[:, None].eq(caption[None]).all(-1)
    valid = groups[:, None].eq(groups[None]) & ~duplicate
    hard = scores.detach().float().masked_fill(~valid, -1e9).argmax(0)
    return valid, hard


def symmetric(scores, valid):
    mask = valid | torch.eye(len(scores), dtype=torch.bool, device=scores.device)
    logits = scores.float().masked_fill(~mask, -1e9)
    labels = torch.arange(len(scores), device=scores.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def rank_loss(model, visual, caption, valid, hard):
    # Same teacher-forced sequence, only the visual evidence changes.
    ids = caption[:, :-1].repeat(2, 1)
    logits = model._decode_text(ids, torch.cat((visual, visual[hard])), ids.eq(3))
    target = caption[:, 1:].repeat(2, 1)
    costs = F.cross_entropy(logits.transpose(1, 2).float(), target, ignore_index=3, reduction="none")
    right, wrong = (costs.sum(1) / target.ne(3).sum(1).clamp_min(1)).chunk(2)
    usable = valid.any(0).float()
    return (F.relu(0.12 + right - wrong) * usable).sum() / usable.sum().clamp_min(1)


def grounded_losses(model, visual, vi, tx, caption, detail, groups):
    scores = vi @ tx.T / .07
    valid, hard = competitors(caption, groups, scores)
    semantic = symmetric(scores, valid)
    ranked = rank_loss(model, visual, caption, valid, hard)
    context = model.encode(text=detail, mask=detail.ne(3))
    # Bind a second, more detailed description to the same visual input.
    detailed = symmetric(vi @ model.features(context).T / .07, valid)
    # A distinct decoder task prefix selects the longer answer.
    prompt = torch.full_like(detail[:, :1], 4 + ord("#"))
    descriptions = torch.cat((detail[:, :1], prompt, detail[:, 1:]), 1)
    inputs = descriptions[:, :-1]
    logits = model._decode_text(inputs, visual, inputs.eq(3))
    describe = F.cross_entropy(logits[:, 1:].transpose(1, 2).float(), detail[:, 1:], ignore_index=3)
    return dict(semantic=semantic, ranked=ranked, detailed=detailed, describe=describe)
