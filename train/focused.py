"""Additional decoder and image updates alongside full-model rehearsal."""
import json
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from data_pipeline.instruction_pairs import example
from data_pipeline.objects import NAMES
from data_pipeline.unified_pairs import tokens
from model_core.grounded_decoder import grounded_loss
from train.joint import mix, objective
from train.language import answers


def traversal(size, count, offset, seed):
    """Visit each index once per pass, resuming from a saved sample count."""
    if size < 1:
        raise ValueError("Empty training split")
    rng = random.Random(seed)
    stride = rng.randrange(1, size+1)
    while math.gcd(stride, size) != 1:
        stride = stride % size + 1
    start = rng.randrange(size)
    return [(start + i*stride) % size for i in range(offset, offset+count)]


def order_example(rng, names):
    a, b, c = rng.sample(names, 3)
    parts = [rng.choice([f"{x} arrived before {y}.", f"{y} arrived after {x}."])
             for x, y in ((a,b), (b,c))]
    rng.shuffle(parts)
    first = rng.choice([True, False])
    return " ".join(parts), "Who arrived first?" if first else "Who arrived last?", a if first else c


def instruction(rng, words):
    a, b = rng.sample(range(1, 101), 2)
    word = rng.choice(words)
    return rng.choice([(f"What is {a} plus {b}?", str(a+b)),
                       (f"Return just the larger number: {a}, {b}.", str(max(a,b))),
                       (f"Repeat only this word: {word}", word),
                       (f"Write {word} twice.", word+" "+word),
                       (f"Is {a} greater than {b}? Answer yes or no.", "yes" if a>b else "no"),
                       (f"Reply with just the sum of {a} and {b}.", str(a+b)),
                       (f"Return the smaller number from {a} and {b}.", str(min(a,b))),
                       (f"Echo this word: {word}", word),
                       (f"Does {a} exceed {b}? Say yes or no.", "yes" if a>b else "no")])


def varied_instruction(rng, words):
    """Rephrase short tasks without drawing prompts from the reporting script."""
    bound = rng.choice([10, 20, 50, 100])
    a, b = rng.sample(range(bound + 1), 2)
    word = rng.choice(words)
    question, answer = rng.choice([
        (f"Add {a} and {b}.", str(a+b)),
        (f"Find the value of {a} + {b}.", str(a+b)),
        (f"Start with {a} coins and gain {b}. How many coins now?", str(a+b)),
        (f"Pick the greater of {a} and {b}.", str(max(a,b))),
        (f"Which number is smaller, {a} or {b}?", str(min(a,b))),
        (f"Is {a} less than {b}?", "yes" if a < b else "no"),
        (f"Write the following word unchanged: {word}", word),
        (f"Give back {word} without any explanation.", word),
        (f"Print a single copy of {word}.", word),
    ])
    return rng.choice(["", "Please respond briefly. ", "Output only the answer. "])+question, answer


def boolean_pairs(rng, names):
    """Hold the question fixed and change only decisive evidence in each pair."""
    a, b, c = rng.sample(names, 3)
    verb = rng.choice(["visited", "called", "hired", "greeted", "helped"])
    color, other = rng.sample(["green", "white", "purple", "black", "orange"], 2)
    obj = rng.choice(["scarf", "bag", "cup", "hat", "bike"])
    action = rng.choice(["leave", "sing", "dance", "run", "swim"])
    pairs = [
        (f"Was {b} {verb} by {a}?", f"{a} {verb} {b}.", f"{b} {verb} {a}."),
        (f"Is the {obj} {color}?", f"The {obj} is {color}.", f"The {obj} is {other}."),
        (f"Did {a} {action}?", f"{a} did {action}.", f"{a} did not {action}."),
        (f"Did {a} finish before {b}?", f"{a} finished before {c}. {c} finished before {b}.",
         f"{b} finished before {c}. {c} finished before {a}."),
    ]
    return [(q, passage, label) for q, pos, neg in pairs
            for passage, label in ((pos, "yes"), (neg, "no"))]


def masked_batch(ids, starts, device):
    ids = ids.long()
    ids = ids[:, :int(ids.ne(3).sum(1).max())]
    labels = ids[:, 1:].clone()
    labels[(torch.arange(1, ids.size(1), device=ids.device)[None] < starts[:, None]) | labels.eq(3)] = -100
    return ids.to(device), labels.to(device)


def contextual_batch(sp, examples, device):
    pairs = [example(sp, dict(instruction=q, context=t, response=y)) for q, t, y in examples]
    if not pairs or None in pairs:
        raise ValueError("Missing or overlength training example")
    ids = torch.from_numpy(np.stack([p[0] for p in pairs]))
    return masked_batch(ids, torch.tensor([p[1] for p in pairs]), device)


def prompt_batch(sp, examples, device):
    return contextual_batch(sp, ((q, "", a) for q, a in examples), device)


def response_cost(core, ids, labels):
    starts = labels.ne(-100).long().argmax(1)+1
    prompt = ids[:, :int(starts.max())]
    prompt = prompt.masked_fill(torch.arange(prompt.size(1), device=ids.device)[None] >= starts[:, None], 3)
    logits = core.piece_logits(ids[:, :-1], core.question_memory(prompt))
    token = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    per_row = token.sum(1) / labels.ne(-100).sum(1).clamp_min(1)
    first = token.gather(1, starts[:, None]-1).flatten()
    return per_row + .35*first


def answer_loss(core, ids, labels):
    return response_cost(core, ids, labels).mean()


def reasoning_loss(core, sp, batch, rng):
    from data_pipeline.reasoning_pairs import render
    examples = []
    for item in batch:
        question, passage, gold = render(item, rng, show_choices=rng.random() < .65)
        wrong = rng.choice([w for w in item["options"] if w != gold])
        # Keep both alternatives under the same token limit and prompt.
        if any(example(sp, dict(instruction=question, context=passage, response=a)) is None
               for a in (gold, wrong)):
            question = item["question"]
        examples.extend([(question, passage, gold), (question, passage, wrong)])
    costs = response_cost(core, *contextual_batch(sp, examples, "cuda"))
    positive, negative = costs.view(-1, 2).unbind(1)
    return positive.mean() + .3*F.softplus(positive-negative).mean()


def object_crops(image, boxes):
    """Pair the largest annotated object in each image with a short class prompt."""
    labels = boxes[:, 0, 0].long().tolist()
    if not all(1 <= label <= len(NAMES) for label in labels):
        raise ValueError("Missing object in crop batch")
    prompts = [tokens("a "+NAMES[label-1].replace("-", " ")) for label in labels]
    caption = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True, padding_value=3)
    x, y, w, h = boxes[:, 0, 1:].float().unbind(1)
    side = (1.15 * torch.maximum(w, h)).clamp(.2, 1.)
    half = side / 2
    zero = torch.zeros_like(x)
    theta = torch.stack([side, zero, 2*x.clamp(half, 1-half)-1,
                         zero, side, 2*y.clamp(half, 1-half)-1], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    return F.grid_sample(image, grid, align_corners=False), caption.to(image.device)


def image_loss(model, inputs, crop=False):
    image, _, caption = inputs
    if crop:
        image, caption = object_crops(image, inputs[1])
    core = model.core
    latent = core.encode(text=caption, mask=caption.ne(3))
    rendered = model.image(core.high_resolution(latent), latent)
    residual = rendered - image
    pixel = residual.abs().mean()
    edges = sum(residual.diff(dim=d).abs().mean() for d in (-1, -2))
    # Penalize mismatches against other captions from this same image batch.
    visual = core.features(core.encode(image=F.avg_pool2d(image, 2)))
    scores = visual @ core.features(latent).T / .1
    same = caption[:, None].eq(caption[None, :]).all(2).float()
    align = F.cross_entropy(scores, same / same.sum(1, keepdim=True))
    return core.render_loss(image, latent) + pixel + .2*edges + .15*align


class Focus:
    cycle = ("english", "image", "instruction", "grounded", "practice", "image",
             "english", "order", "instruction", "image", "practice", "grounded")

    def __init__(self, root, tasks, supplement=False, reasoning=False):
        self.tasks = tasks
        self.words = sorted({w.lower() for _, question, _ in tasks.rows
                             for w in question.split() if 3 <= len(w) <= 8 and w.isascii() and w.isalpha()})
        self.names = sorted({w for _, _, answer in tasks.rows for w in answer.split()
                             if w.istitle() and w.isascii() and w.isalpha() and 3 <= len(w) <= 9
                             and w not in {"After", "Before", "Arrived", "First", "Last"}})
        with np.load(root/"knowledge/examples.npz") as data:
            offset = len(tasks.media.instructions)-len(data["ids"])
            self.english = (offset + np.flatnonzero((data["language"]=="en") & (data["split"]==0))).tolist()
        self.pools = dict(english=self.english, image=tasks.media.extended["scene"][0],
                          instruction=tasks.media.extended["instruction"][0], grounded=tasks.rows)
        self.supplement = supplement
        if supplement:
            self.cycle = ("nq", "caption", "practice", "grounded", "boolq", "image",
                          "english", "order", "instruction", "nq", "caption", "unsupported",
                          "practice", "grounded", "instruction", "image", "english", "nq")
            self.qa = {}
            for name in ("nq", "boolq"):
                with np.load(root/"foundation"/f"{name}-train.npz") as d:
                    self.qa[name] = torch.from_numpy(d["ids"]), torch.from_numpy(d["starts"])
                    self.pools[name] = range(len(d["ids"]))
            for name, file in (("caption", "paired-scenes"), ("unsupported", "unsupported")):
                with (root/"foundation"/f"{file}.jsonl").open(encoding="utf8") as f:
                    self.pools[name] = [json.loads(line) for line in f]
            if reasoning:
                self.cycle += ("commonsense", "qasc", "quartz")
                for source in self.cycle[-3:]:
                    self.pools[source] = []
                with (root/"foundation/reasoning.jsonl").open(encoding="utf8") as f:
                    for line in f:
                        row = json.loads(line)
                        if row["split"] == 0:
                            self.pools[row["source"]].append(row)
            if any(not pool for pool in self.pools.values()):
                raise ValueError("Missing supplemental training rows")
        print("focus pools", {k:len(v) for k,v in self.pools.items()}, flush=True)

    def loss(self, model, task, rng, counts):
        data = self.tasks
        if task in self.pools:
            size = {"english":16, "image":5, "instruction":6, "grounded":6,
                    "nq":12, "boolq":5, "caption":5, "unsupported":4,
                    "commonsense":3, "qasc":3, "quartz":3}[task]
            pool = self.pools[task]
            ix = traversal(len(pool), size, counts["focus/"+task]*size, 79)
            batch = [pool[i] for i in ix]
        if task in ("commonsense", "qasc", "quartz"):
            return reasoning_loss(model.core, data.sp, batch, rng)
        if task in ("nq", "boolq"):
            ids, starts = self.qa[task]
            loss = answer_loss(model.core, *masked_batch(ids[batch], starts[batch], "cuda"))
            if task == "boolq":
                short = contextual_batch(data.sp, boolean_pairs(rng, self.names), "cuda")
                loss = .65*loss + .35*answer_loss(model.core, *short)
            return loss
        if task == "caption":
            pixels, boxes, _ = data.media.extra("scene", [(i,j) for i,j,_ in batch], "cuda")
            captions = torch.nn.utils.rnn.pad_sequence([tokens(t, 240) for _,_,t in batch],
                                                       batch_first=True, padding_value=3).cuda()
            return image_loss(model, (pixels, boxes, captions))
        if task == "image":
            return image_loss(model, data.media.extra("scene", batch, "cuda"),
                              crop=counts["focus/image"] % 2 == 1)
        if task in ("instruction", "english"):
            return answer_loss(model.core, *data.media.extra("instruction", batch, "cuda"))
        if task == "practice":
            practice = [(varied_instruction if self.supplement and i%2 else instruction)(rng, self.words)
                        for i in range(16)]
            return answer_loss(model.core, *prompt_batch(data.sp, practice, "cuda"))
        if task == "unsupported":
            rows = [(text, q, None) for text, q in batch] + rng.sample(data.rows, 4)
        elif task == "order":
            rows = [order_example(rng, self.names) for _ in range(10)]
        elif task == "grounded":
            rows = mix(batch, 0, 6, 2)
        else:
            raise ValueError(task)
        outputs, gold, positive = answers(model, data.sp, rows, data.scale)
        return grounded_loss(model, data.sp, rows, outputs) + .3*objective(outputs, gold, positive)
