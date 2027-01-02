"""Integrate the existing byte decoder, then rehearse corroborated facts on GPU."""
from collections import defaultdict
import hashlib
import random

import torch
from torch.nn import functional as F

from data_pipeline.auto_lessons import bucket
from data_pipeline.topic_research import TEMPLATES, group, recent
from data_pipeline.web_facts import latest
from model_core.factual_memory import FactualMemory
from model_core.topic_decoder import features, targets

FORMS = {
    "book": (*TEMPLATES["book"][:3], "Who penned {s}?", "The book {s} was written by whom?"),
    "planet": (*TEMPLATES["planet"][:3], "When did astronomers discover {s}?",
               "Year the planet {s} was discovered?"),
    "paper": (*TEMPLATES["paper"][:3], "In which year was {s} first published?",
              "Give {s}'s publication date as a year."),
    "capital": ("What is the capital of {s}?", "Name the capital city of {s}.",
                "Which city serves as the capital of {s}?", "Capital of {s}?"),
    "number": ("What atomic number does {s} have?", "What is the atomic number of {s}?",
               "Give the atomic number for {s}."),
    "symbol": ("Give the chemical symbol for {s}.", "What is the chemical symbol for {s}?",
               "Element symbol for {s}?"),
}
TEST = {
    "book": "Can you tell me who wrote {s}?",
    "planet": "When was {s} discovered by astronomers?",
    "paper": "Please tell me the publication year of {s}.",
    "capital": "Which city is {s}'s capital?",
    "number": "Tell me {s}'s atomic number.",
    "symbol": "What is {s}'s chemical symbol?",
}


def records(folder):
    for row in recent(folder):
        if row["agreed"] and group(row) >= 2 and len(row["value"].encode()) < 40:
            yield row["kind"], row["subject"], row["value"]
    for data in latest(folder):
        for subject, item in data["verified"].items():
            if bucket(data["topic"]+" "+subject) < 2:
                continue
            if data["topic"] == "elements":
                yield "number", subject, item["value"][0]
                yield "symbol", subject, item["value"][1]
            elif len(item["value"].encode()) < 40:
                yield "capital", subject.title(), item["value"]


def curriculum(folder, cap=512):
    groups = defaultdict(list)
    for kind, subject, answer in records(folder):
        groups[kind].append((subject, answer))
    result = []
    for kind in sorted(groups):
        rows = sorted(groups[kind], key=lambda x: hashlib.sha256(x[0].encode()).digest())
        result.extend((kind, subject, value) for subject, value in rows[:cap])
    return result


def prepare(rows, device):
    questions, answers = [], []
    for kind, subject, value in rows:
        for form in FORMS[kind]:
            questions.append(form.format(s=subject))
            answers.append(value)
    return features(questions).to(device), targets(answers).to(device)


@torch.inference_mode()
def retention(workspace, rows):
    ids = features([FORMS[k][0].format(s=s) for k,s,_ in rows]).to(workspace.factual.known.weight.device)
    logits, confidence = workspace.factual(ids, workspace.refine)
    labels = targets([v for _,_,v in rows]).to(ids.device)
    costs = F.cross_entropy(logits.transpose(1,2), labels, ignore_index=-100)
    raw = workspace.factual.decoder.decode(logits)
    correct = sum(a == value and min(p, trust) >= .9
                  for (_,_,value), (a,p), trust in zip(rows, raw, confidence.sigmoid().tolist(), strict=True))
    return dict(accuracy=correct/len(rows), loss=float(costs), n=len(rows))


def attach(model, opt, state):
    memory = FactualMemory().to(next(model.parameters()).device)
    model.workspace.factual = memory
    opt.add_param_group(dict(params=list(memory.parameters()), lr=.0001))
    state["config"]["factual"] = True
    return memory


def loss(workspace, ids, labels, negatives=None):
    all_ids = ids
    if negatives is not None:
        width = max(ids.size(1), negatives.size(1))
        all_ids = torch.cat([F.pad(x, (0,width-x.size(1))) for x in (ids, negatives)])
    logits, known = workspace.factual(all_ids, workspace.refine)
    correct = torch.arange(len(all_ids), device=ids.device) < len(ids)
    token = F.cross_entropy(logits[:len(ids)].transpose(1,2), labels, ignore_index=-100)
    return token + .15*F.binary_cross_entropy_with_logits(known, correct.float())


def decoys(seed, count):
    rng = random.Random(seed)
    return [rng.choice(FORMS[rng.choice(sorted(FORMS))]).format(
        s=rng.choice(["HXP-", "NRT ", "Tales of ", "Journey to ", ""]) +
        "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(4, 11))).title()
        + rng.choice(["", f" {rng.randrange(1,9999)} b"])) for _ in range(count)]


def warm(model, folder, steps=900):
    workspace = model.workspace
    memory = workspace.factual
    source = folder/"pre-integration.pt"
    if not source.is_file():
        from train.language import atomic
        atomic(torch.load(folder/"topic-head.pt", map_location="cpu", weights_only=True), source)
    old = torch.load(source, map_location="cpu", weights_only=True)
    memory.decoder.load_state_dict(old["weights"])
    rows = curriculum(folder)
    if not rows:
        raise ValueError("No corroborated facts for integration")
    ids, labels = prepare(rows, "cuda")
    negatives = features(decoys(551, 2048)).cuda()
    optimizer = torch.optim.AdamW(memory.parameters(), lr=.002)
    model.requires_grad_(False).eval()
    memory.requires_grad_(True).train()
    print("factual warm-up", len(rows), "relations", len(ids), "questions", flush=True)
    try:
        for i in range(steps):
            ix = torch.randint(len(ids), (48,), device="cuda")
            bad = torch.randint(len(negatives), (12,), device="cuda")
            cost = loss(workspace, ids[ix], labels[ix], negatives[bad])
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(memory.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if (i+1)%150 == 0:
                print("factual", i+1, float(cost.detach()), flush=True)
        missing = [k for k,p in memory.named_parameters() if p.grad is None or not p.grad.isfinite().all()]
        if missing:
            raise RuntimeError(f"Missing factual gradients {missing}")
        check = retention(workspace, rows[:128])
        print("integration sanity check", check, flush=True)
        if check["accuracy"] < .7:
            raise RuntimeError("Factual recall too weak to publish. Parent remains intact.")
    finally:
        model.requires_grad_(True).train()
        model.core.objects.backbone.eval()
    return rows


def rehearse(workspace, rows, rng):
    ids, labels = prepare(rng.sample(rows, min(3,len(rows))), "cuda")
    negatives = features(decoys(rng.randrange(2**32), 4)).cuda()
    return loss(workspace, ids, labels, negatives)
