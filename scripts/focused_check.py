"""CPU comparison of answer generation and caption-conditioned image prediction."""
import argparse
import itertools
import json
from pathlib import Path
import random

import numpy as np
import torch

from data_pipeline.omni_batches import Corpus
from model_core.grounded_decoder import generate
from model_core.inference import Session
from data_pipeline.unified_pairs import tokens
from scripts.foundation_check import held_text
from scripts.independent_qa import sample
from scripts.knowledge_eval import measure
from scripts.unified_generate import picture
from train.foundation_tasks import language_loss
from train.focused import prompt_batch


def english(root):
    with np.load(root/"knowledge/examples.npz") as data:
        pool = np.flatnonzero((data["language"]=="en") & (data["split"]==2))
        ix = random.Random(49).sample(pool.tolist(), 256)
        return torch.tensor(data["ids"][ix]).long(), torch.tensor(data["starts"][ix]).long()


def instructions():
    for i, word in enumerate("lamp tiger book pencil glass lion paper mouse cat dog star car cup pond moon cloudless".split()):
        a, b = 51+i, 87-i
        if i % 2:
            a, b = b, a
        yield f"What is {a} plus {b}?", str(a+b)
        yield f"Return just the larger number: {a}, {b}.", str(max(a,b))
        yield f"Repeat only this word: {word}", word
        yield f"Write {word} twice.", word+" "+word
        yield f"Is {a} greater than {b}? Answer yes or no.", "yes" if a>b else "no"


def transfer(root, core, sp):
    # Different wording and arithmetic results from the fixed-format probes.
    rng = random.Random(822)
    groups = {"addition": [], "larger": [], "repeat": [], "compare": []}
    for word in "lion amber seed plum rock daisy silver eel towel fern shoe pink sand glass rail pool".split():
        a, b = rng.sample(range(1, 51), 2)
        groups["addition"].append((f"Calculate {a} + {b}.", str(a+b)))
        groups["larger"].append((f"Which is larger, {a} or {b}? Give the number.", str(max(a,b))))
        groups["repeat"].append((f"Copy the word {word} exactly once.", word))
        groups["compare"].append((f"Is {a} bigger than {b}? Reply yes or no.", "yes" if a>b else "no"))
    results = {}
    for key, cases in groups.items():
        ids, labels = prompt_batch(sp, cases, "cpu")
        results[key] = exact(core, ids, labels.ne(-100).long().argmax(1)+1)
    with np.load(root/"next-data/instructions.npz") as data:
        ix = rng.sample(np.flatnonzero(data["split"] == 2).tolist(), 64)
        results["dolly"] = exact(core, torch.tensor(data["ids"][ix]).long(),
                                 torch.tensor(data["starts"][ix]).long())
    return results


@torch.inference_mode()
def extra_checks(root, path):
    step = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["foundation_step"]
    out = path.parent/f"focus-eval-{step}"
    out.mkdir(exist_ok=True)
    with Session(path, device="cpu") as session:
        core = session.model.core
        for name in ("a red apple", "a mountain lake", "a yellow school bus"):
            torch.manual_seed(728)
            image = core.synthesize(tokens(name)[None])[0]
            picture(image).save(out/("flow_"+name.replace(" ", "_")+".png"))
        results = transfer(root, core, session.sp)
        (out/"transfer.json").write_text(json.dumps(results, indent=2))
        print(step, json.dumps(results), flush=True)


def reasoning():
    for a,b,c in (("Arun","June","Kai"), ("Mina","Sami","Noor"), ("Liam","Ana","Rae")):
        for x,y in itertools.product([0,1],repeat=2):
            parts = [f"{a} arrived before {b}." if x else f"{b} arrived after {a}.",
                     f"{b} arrived before {c}." if y else f"{c} arrived after {b}."]
            for order in (parts, parts[::-1]):
                for when,gold in (("first",a), ("last",c)):
                    yield " ".join(order), f"Who arrived {when}?", gold


def exact(core, rows, starts):
    total = tokens = nll = 0
    for ids, offsets in zip(rows.split(8), starts.split(8), strict=True):
        result = measure(core, ids[:, :int(ids.ne(3).sum(1).max())], offsets)
        total += result["full_exact"]
        tokens += result["tokens"]
        nll += result["full"]
    return dict(n=len(rows), exact=total, loss=nll/tokens)


def images(session, media, out):
    model = session.model
    image, _, caption = media.batch("scene", 16, random.Random(84), "cpu", test=True)
    z = model.core.encode(text=caption, mask=caption.ne(3))
    rendered = model.image(model.core.high_resolution(z), z)
    for name in ("a red apple", "a mountain lake", "a yellow school bus"):
        picture(session.render_media(name)["image"][0]).save(out/(name.replace(" ", "_")+".png"))
    paired = (image-rendered).abs().mean()
    swapped = (image-rendered.roll(1,0)).abs().mean()
    return dict(mae=float(paired), shuffled_mae=float(swapped))


@torch.inference_mode()
def check(root, path, media, qa, reading, text):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    step = state["foundation_step"]
    del state
    out = path.parent/f"focus-eval-{step}"
    out.mkdir(exist_ok=True)
    result = dict(step=step)
    with Session(path, device="cpu") as s:
        core = s.model.core
        result["images"] = images(s, media, out)
        result["text"] = sum(float(language_loss(core, v, False)) for v in text.values())/len(text)
        ids, labels = prompt_batch(s.sp, list(instructions()), "cpu")
        result["instructions"] = exact(core, ids, labels.ne(-100).long().argmax(1)+1)
        result["english"] = exact(core, *qa)
        print(json.dumps(result), flush=True)
        questions = ["What is 7 plus 5?", "What is the capital of France?", "Why do plants need sunlight?",
                     "Repeat only this word: lamp", "Is 51 greater than 87? Answer yes or no."]
        answers = {q:generate(s, q) for q in questions}
        print(json.dumps(answers), flush=True)
        examples = {}
        for name, rows in [("order",list(reasoning())), ("passages",reading)]:
            cases = []
            for context, question, gold in rows:
                answer = generate(s, question, context, limit=16)
                accepted = [gold] if isinstance(gold, str) else sorted(gold)
                cases.append(dict(context=context, question=question, expected=accepted,
                                  generated=answer, correct=answer in accepted))
            examples[name] = cases
            result[name] = sum(r["correct"] for r in cases)
            if name == "order":
                result["both"] = sum(a["correct"] and b["correct"] for a,b in zip(cases[::2],cases[1::2]))
            print(name, result[name], flush=True)
        (out/"examples.json").write_text(json.dumps(dict(direct=answers, **examples),indent=2), encoding="utf8")
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("train/runs")
    if args.transfer:
        for path in args.paths:
            extra_checks(root, path)
        raise SystemExit
    media = Corpus(root/"omni-data", [], count=10, replay=False)
    qa = english(root)
    reading = sample(root, fresh=True)[:48]
    text = held_text(root/"foundation")
    for path in args.paths:
        check(root, path, media, qa, reading, text)
