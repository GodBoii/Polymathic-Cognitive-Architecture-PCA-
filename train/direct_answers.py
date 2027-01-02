"""Repeated question-only supervision with an explicit question memory control."""
import numpy as np
import torch
from torch.nn import functional as F

from train.focused import masked_batch, traversal


def answer_cost(logits, labels, whitespace):
    costs = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    content = labels.ne(-100) & labels.ne(2) & labels.ne(whitespace)
    first = content.long().argmax(1)
    mean = costs.sum(1) / labels.ne(-100).sum(1).clamp_min(1)
    return mean + .4 * costs.gather(1, first[:, None]).flatten() * content.any(1)


def conditioned_loss(core, ids, labels, whitespace):
    starts = labels.ne(-100).long().argmax(1) + 1
    prompt = ids[:, :int(starts.max())]
    prompt = prompt.masked_fill(torch.arange(prompt.size(1), device=ids.device) >= starts[:, None], 3)
    memory = core.question_memory(prompt)
    # Change only encoded memory. The decoder still sees the true question and
    # the same answer prefix, so prefix fluency alone cannot win the comparison.
    prefix = ids[:, :-1]
    logits = core.piece_logits(prefix, memory)
    cost = answer_cost(logits, labels, whitespace)
    negative = answer_cost(core.piece_logits(prefix, memory.roll(1, 0)), labels, whitespace)
    # Comparing identical answers would penalize valid associations.
    compact = labels.gather(1, (starts[:, None]-1 + torch.arange(labels.size(1), device=ids.device))
                            .clamp_max(labels.size(1)-1))
    compact = compact.masked_fill(compact.eq(2), -100)
    distinct = compact.ne(compact.roll(1, 0)).any(1) & prompt.ne(prompt.roll(1, 0)).any(1)
    margin = F.relu(.25 + cost - negative)
    return cost.mean() + .3*(margin*distinct).sum()/distinct.sum().clamp_min(1)


class DirectAnswers:
    schedule = ("nq", "new", "english", "new", "nq", "english")

    def __init__(self, root, focus):
        media = focus.tasks.media
        self.whitespace = focus.tasks.sp.piece_to_id("▁")
        self.data = {"english": (media.instructions[focus.english], media.starts[focus.english]),
                     "nq": focus.qa["nq"]}
        with np.load(root/"foundation/direct.npz") as d:
            train = d["split"] == 0
            self.data["new"] = torch.from_numpy(d["ids"][train]), torch.from_numpy(d["starts"][train])
        print("direct pools", {k: len(v[0]) for k,v in self.data.items()}, flush=True)

    def batch(self, step, counts):
        source = self.schedule[step % len(self.schedule)]
        ids, starts = self.data[source]
        ix = traversal(len(ids), 8, counts["direct/"+source], 8647)
        return source, masked_batch(ids[ix], starts[ix], "cuda")
