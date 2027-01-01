"""Continuous joint grammar and answer verification training on the local GPU."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import time

import sentencepiece as spm
import torch
from filelock import FileLock

from data_pipeline.grammar import contrasts, variations
from data_pipeline.meaning_pairs import encode
from data_pipeline.omni_fetch import checksum
from model_core.event_bridge import bind
from model_core.contrast import adjust_batch
from model_core.multitask import MultitaskPCA
from model_core.semantic_loop import objective as inference_loss
from model_core.workspace import decision
from train.event_bridge import balanced, interventions
from train.joint import mix, objective, prepare, shortlist
from train.semantic_loop import dataset, support
from train.workspace import examples


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def on_battery():
    if os.name != "nt":
        return False
    import ctypes
    status = (ctypes.c_ubyte * 12)()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(status)) and status[0] == 0


def replay():
    pairs = [(q, a, b) for _, q, a, b in contrasts()]
    pairs.extend(variations())
    pairs.extend(interventions(random.Random(1456)))
    pairs.extend(balanced(random.Random(946)))
    random.Random(778).shuffle(pairs)
    x = torch.tensor([encode(*bind(q, s)) for q, a, b in pairs for s in (a, b)],
                     dtype=torch.int16)
    ids = torch.arange(len(x))
    return x, ids % 2, ids // 2


def atomic(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def initialize(root):
    parent = root / "private/expanded.pt"
    grammar = root / "meaning/grammar5m.pt"
    state = load(parent)
    state["config"]["language"] = True
    state["language_parents"] = [checksum(p) for p in (parent, grammar)]
    model = MultitaskPCA(**state["config"])
    weights = state.pop("model")
    weights.update({"workspace.language.grammar." + k: v for k, v in load(grammar).items()})
    missing, extra = model.load_state_dict(weights, strict=False)
    expected = {"workspace.language.project." + k for k in model.workspace.language.project.state_dict()}
    if extra or set(missing) != expected:
        raise ValueError(f"Incompatible checkpoint {missing}, {extra}")
    model.fusion = tuple(state["selection"][:2])
    model.requires_grad_(False).eval()
    ws = model.workspace
    groups = [(ws.language.grammar, 2e-5), (ws.language.project, 3e-4),
              (ws.check, 3e-5), (ws.related, 3e-5), (ws.rank, 3e-5), (ws.keys, 2e-5)]
    model.cuda()
    opt = torch.optim.AdamW([dict(params=m.requires_grad_(True).parameters(), lr=lr)
                             for m, lr in groups], fused=True)
    return state, model, opt


def answers(model, sp, rows, scale):
    texts = [(t, q) for t, q, _ in rows]
    x, q, p, gold, positive = prepare(rows, sp, "cuda")
    trace, pairs, dense, valid = model.analyze(x, q, p, texts=texts)
    trace = adjust_batch(trace, model.contrast, scale, texts, pairs)
    allowed = valid & trace[-1][0].gt(-1000)
    return (trace, pairs, dense, allowed), gold, positive


@torch.no_grad()
def validate(model, state, sp, rows, dev):
    ws = model.workspace
    ws.language.eval()
    correct = accepted = mismatch = negatives = 0
    for i in range(0, len(rows), 12):
        batch = mix(rows, i, 12, 12)
        (trace, pairs, _, valid), gold, positive = answers(model, sp, batch, state["contrast"]["scale"])
        winner, score = decision(trace, state["selection"][2])
        emitted = score >= model.threshold
        hit = shortlist(gold, pairs, valid).gather(1, winner[:, None]).flatten()
        correct += int((emitted & hit).sum())
        accepted += int((emitted & positive).sum())
        mismatch += int((emitted & ~positive).sum())
        negatives += int((~positive).sum())
    metrics = {}
    for task, (x, y, _) in dev.items():
        scores = support(*ws.language.grammar(x))
        metrics[task] = round(float(((scores >= .33) == (y == 0)).float().mean()), 4)
    quality = (correct - .35*(accepted-correct) - mismatch)/len(rows) + sum(metrics.values())/len(metrics)
    return dict(correct=correct, accepted=accepted, n=len(rows), mismatch=mismatch,
                negatives=negatives, accuracy=metrics, quality=quality)


def restore(path, model, opt, parents, rng):
    data = load(path)
    if data["parents"] != parents:
        raise ValueError("Resume checkpoint has different parent weights")
    model.workspace.load_state_dict(data["workspace"])
    opt.load_state_dict(data["optimizer"])
    rng.setstate(data["random"])
    torch.set_rng_state(data["cpu"])
    torch.cuda.set_rng_state(data["gpu"])
    return data["step"], data["best"]


def train(root, limit, interval):
    folder = root / "private/language"
    folder.mkdir(exist_ok=True)
    stop = folder / "STOP"
    resume = folder / "resume.pt"
    torch.manual_seed(438)
    torch.set_num_threads(2)
    rng = random.Random(438)
    state, model, opt = initialize(root)
    ws = model.workspace
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    rows, validation, _ = examples(root, sp)
    random.Random(575).shuffle(validation)
    validation = validation[:120]
    train_data = dataset(root / "meaning", False, "cpu")
    train_data["grammar"] = replay()
    dev = {k: tuple(t[:384].cuda() for t in v) for k, v in dataset(root / "meaning", True, "cpu").items()}
    params = [p for p in model.parameters() if p.requires_grad]
    tasks = ("mnli", "qnli", "span", "direction", "mnli", "temporal", "qnli", "causal", "grammar")
    step, best = 0, float("-inf")
    if resume.exists():
        step, best = restore(resume, model, opt, state["language_parents"], rng)
    print(json.dumps(dict(pid=os.getpid(), device=torch.cuda.get_device_name(), start=step,
                          parameters=sum(p.numel() for p in model.parameters()),
                          trainable=sum(p.numel() for p in params))), flush=True)
    if step == 0:
        print(json.dumps(dict(step=0, dev=validate(model, state, sp, validation, dev))), flush=True)
    while not stop.exists() and (not limit or step < limit):
        if step % 25 == 0 and on_battery():
            print(json.dumps(dict(paused_on_battery=step)), flush=True)
            while on_battery() and not stop.exists():
                time.sleep(5)
            if stop.exists():
                break
        if step % 50 == 0 and shutil.disk_usage(folder).free < 4 * 2**30:
            raise RuntimeError("Low disk space, resume from last checkpoint")
        ws.language.train()
        opt.zero_grad(set_to_none=True)
        task = tasks[step % len(tasks)]
        data = train_data[task]
        begin = rng.randrange(0, len(data[0])-127, 2 if task == "grammar" else 1)
        x, y, groups = (v[begin:begin+128].cuda() for v in data)
        semantic = inference_loss(*ws.language.grammar(x), y, groups)
        (.3 * semantic).backward()
        batch = mix(rng.sample(rows, 8), 0, 8, 4)
        outputs, gold, positive = answers(model, sp, batch, state["contrast"]["scale"])
        qa = objective(outputs, gold, positive)
        qa.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % 25 == 0 or step == 1:
            print(json.dumps(dict(step=step, task=task, inference=float(semantic.detach()),
                                  qa=float(qa.detach()), peak_mib=torch.cuda.max_memory_allocated()//2**20,
                                  time=time.time())), flush=True)
        if step % interval == 0 or step == limit or stop.exists():
            report = validate(model, state, sp, validation, dev)
            if report["quality"] > best:
                best = report["quality"]
                atomic(dict(state, model={k: v.cpu() for k, v in model.state_dict().items()},
                            language_step=step, language_dev=report), folder / "best.pt")
            atomic(dict(step=step, best=best, parents=state["language_parents"],
                        workspace=ws.state_dict(), optimizer=opt.state_dict(), random=rng.getstate(),
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), resume)
            print(json.dumps(dict(step=step, dev=report, best=best)), flush=True)
    print(json.dumps(dict(stopped=step)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, default=0, help="Absolute step limit, zero runs until STOP")
    parser.add_argument("--interval", type=int, default=250)
    args = parser.parse_args()
    if args.until < 0 or args.interval < 1:
        parser.error("Expected nonnegative limit and positive interval")
    root = Path("train/runs")
    with FileLock(root / "private/language.lock", timeout=0):
        train(root, args.until, args.interval)
