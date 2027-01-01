"""Warm-start the 116M local multitask checkpoint without modifying the parent."""
import argparse
from pathlib import Path
import random

import sentencepiece as spm
import torch

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.expansion import UNIFIED, counts, expand
from model_core.multitask import MultitaskPCA
from scripts.semantic_memory import vector
from train.landing import learn, score, worlds
from train.multitask import action_loss, answer_loss, date_check, date_loss
from train.workspace import examples


def initialize(folder):
    path = folder / "pca.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["version"] != 3 or state["config"].get("expanded"):
        raise ValueError("Expected the original multitask checkpoint")
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state.pop("model"))
    model.fusion = tuple(state["selection"][:2])
    model.requires_grad_(False)
    expand(model, UNIFIED)
    state["config"]["expanded"] = True
    state["expansion_parent"] = checksum(path)
    print(counts(model), flush=True)
    return model, state


@torch.no_grad()
def save(model, state, sp, path, steps):
    model.eval()
    memory = state["semantic"]
    questions = [row[0] for row in memory["rows"]]
    memory["keys"] = torch.cat([vector(sp, model.recall, questions[i:i+64]).cpu()
                                for i in range(0, len(questions), 64)])
    state.update(model=model.cpu().state_dict(), expansion_steps=steps)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def check(model, years, held, landing):
    model.eval()
    x, history, labels, _ = held
    first = labels[:, 0] != -100
    preds = model.actions(x[first], history[first, :1])[0][:, 0].argmax(-1)
    print(dict(dates=date_check(model, years), landing=score(model.pilot, landing, "policy"),
               first_actions=int((preds == labels[first, 0]).sum()), total=int(first.sum())), flush=True)


def train(root, steps):
    if steps < 3:
        raise ValueError("At least three steps are needed to cover all media")
    torch.manual_seed(718)
    torch.set_num_threads(2)
    rng = random.Random(718)
    folder = root / "private"
    model, state = initialize(folder)
    schema, train_rows, held = trajectories.load(folder, "cuda")
    if schema != state["schema"]:
        raise ValueError("Trajectory vocabulary changed")
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    rows = examples(root, sp)[0]
    media = Corpus(root / "omni-data", [], count=10, replay=False)
    years = torch.tensor([[int(r[1][:4])-1500, int(r[2][:4])-1500] for r in state["dates"]], device="cuda")
    pool, landing = (s.cuda() for s in worlds())
    model.cuda()
    check(model, years, held, landing)
    params = [p for k, p in model.named_parameters() if p.requires_grad and not k.startswith("pilot.")]
    opt = torch.optim.AdamW(params, lr=3e-5, fused=True)
    pilot = torch.optim.AdamW(model.pilot.net[2].delta.parameters(), lr=3e-5, fused=True)
    # Keep parent dropout off. Backpropagate objectives separately to limit peak memory.
    updated = set()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        kind = ("speech", "video", "image")[step % 3]
        inputs = media.batch("scene" if kind == "image" else kind, 3, rng, "cuda")
        losses = {}
        for name, objective in (
            ("tools", lambda: action_loss(model, train_rows)),
            ("dates", lambda: .3 * date_loss(model, years)),
            ("reading", lambda: .25 * answer_loss(model, sp, rng.sample(rows, 8), "cuda")),
            (kind, lambda: .12 * model.media_loss(sp, kind, *inputs)),
        ):
            loss = objective()
            loss.backward()
            losses[name] = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        learn(model.pilot, pool, pilot)
        if step == 2 or step + 1 == steps or (step + 1) % 20 == 0:
            for path, *_ in UNIFIED:
                weight = model.get_submodule(path).delta[-1].weight
                if not torch.isfinite(weight).all():
                    raise ValueError(f"Nonfinite weights in {path}")
                if weight.detach().abs().max() > 0:
                    updated.add(path)
            print(step + 1, losses, "updated", len(updated),
                  "peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    missing = {row[0] for row in UNIFIED} - updated
    if missing:
        raise RuntimeError(f"No training signal at {missing}")
    check(model, years, held, landing)
    save(model, state, sp, folder / "expanded.pt", steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60)
    train(Path("train/runs"), parser.parse_args().steps)
