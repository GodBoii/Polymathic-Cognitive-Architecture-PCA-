"""Continuous, device-local pretraining and joint task rehearsal for unified PCA."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import time

from filelock import FileLock
import sentencepiece as spm
import torch

from data_pipeline.omni_fetch import checksum
from model_core.multitask import MultitaskPCA
from scripts.semantic_memory import vector
from train.foundation_tasks import Tasks, language_loss
from train.language import atomic, load, on_battery


CYCLE = ("qa", "mnli", "scene", "recall", "actions", "speech", "calendar",
         "qnli", "video", "documents", "grammar", "pilot", "spatial", "av",
         "replay", "reading", "instruction", "multilingual", "direction", "temporal",
         "causal", "span", "qa", "grammar")


def initialize(folder):
    parent = folder/"parent.pt"
    state = load(parent)
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state.pop("model"))
    model.fusion = tuple(state["selection"][:2])
    model.requires_grad_(True).cuda().train()
    model.core.objects.backbone.eval()
    # Preserve negative gradients in inactive squeeze/excitation channels
    # during fine-tuning. Inference retains the parent's standard ReLUs.
    from torchvision.ops import SqueezeExcitation
    for block in model.core.objects.backbone.modules():
        if isinstance(block, SqueezeExcitation):
            block.activation = torch.nn.LeakyReLU(.01)
    groups = []
    for name, module in model.named_children():
        rate = 8e-6 if name in ("core", "recall", "reader", "pilot") else 1.5e-5
        groups.append(dict(params=module.parameters(), lr=rate))
    opt = torch.optim.AdamW(groups, fused=True, weight_decay=.005)
    state["foundation_parent"] = checksum(parent)
    return model, state, opt


@torch.no_grad()
def publish(model, state, sp, path, step):
    model.eval()
    memory = state["semantic"].copy()
    questions = [r[0] for r in memory["rows"]]
    memory["keys"] = torch.cat([vector(sp, model.recall, questions[i:i+64]).cpu()
                                for i in range(0,len(questions),64)])
    weights = {k:v.cpu() for k,v in model.state_dict().items()}
    atomic(dict(state, semantic=memory, model=weights, foundation_step=step), path)
    model.train()
    model.core.objects.backbone.eval()


def save(folder, model, state, opt, rng, step, seen, counts):
    atomic(dict(step=step, parent=state["foundation_parent"], model=model.state_dict(),
                optimizer=opt.state_dict(), sampler=rng.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(), seen=sorted(seen), counts=dict(counts)), folder/"resume.pt")


def resume(path, model, state, opt, rng):
    data = load(path)
    if data["parent"] != state["foundation_parent"]:
        raise ValueError("Different foundation parent")
    model.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    rng.setstate(data["sampler"])
    torch.set_rng_state(data["cpu"])
    torch.cuda.set_rng_state(data["cuda"])
    return data["step"], set(data["seen"]), Counter(data["counts"])


def train(root, limit, interval, focused=False, supplement=False, reasoning=False, direct=False, autonomous=False,
          integrate=False, transfer=False):
    torch.set_num_threads(2)
    torch.manual_seed(981)
    rng = random.Random(981)
    folder = root/"private/foundation"
    model, state, opt = initialize(folder)
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    parameters = dict(model.named_parameters())
    total = sum(p.numel() for p in parameters.values())
    if total != 121020883 or not all(p.requires_grad for p in parameters.values()):
        raise ValueError("Unexpected parameter budget or frozen module")
    print("GPU", torch.cuda.get_device_name(), "PID", os.getpid(), "trainable", total, flush=True)
    tasks = Tasks(root, state, sp)
    step, seen, counts = 0, set(), Counter()
    path = folder/"resume.pt"
    control = None
    if autonomous:
        from train.autonomous import Coach, current
        direct = True
        control = current(folder/"auto")
        if control:
            path = folder/"auto"/control["slot"]/"resume.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    if path.exists():
        if control and control.get("factual"):
            from train.factual_memory import attach
            attach(model, opt, state)
        if control and control.get("transfer"):
            from train.transfer import attach as attach_transfer
            attach_transfer(model, opt, state)
        step, seen, counts = resume(path, model, state, opt, rng)
        if control and "counts" in control:
            counts = Counter(control["counts"])
    if direct:
        reasoning = True
    if reasoning:
        supplement = focused = True
        counts.setdefault("reasoning_start", step)
        state["reasoning_start"] = counts["reasoning_start"]
    if focused:
        from train.focused import Focus
        focus = Focus(root, tasks, supplement=supplement, reasoning=reasoning)
        if supplement:
            counts.setdefault("supplement_start", step)
            state["supplement_start"] = counts["supplement_start"]
        counts.setdefault("focus_start", step)
        state["focus_start"] = counts["focus_start"]
    if direct:
        from train.direct_answers import DirectAnswers, conditioned_loss
        direct_data = DirectAnswers(root, focus)
        counts.setdefault("direct_start", step)
        state["direct_start"] = counts["direct_start"]
        model.separate_evidence = True
    print("start", step, "parent", state["language_step"], flush=True)
    stop = folder/"STOP"
    if integrate and not hasattr(model.workspace, "factual"):
        from train.factual_memory import attach, warm
        from train.autonomous import persist, write_json
        if not control or stop.exists() or on_battery():
            raise RuntimeError("Integration requires the accepted model, AC power and no STOP marker")
        attach(model, opt, state)
        warm(model, folder/"auto/web")
        seen.update(k for k,p in model.named_parameters() if k.startswith("workspace.factual.") and p.grad is not None)
        opt.zero_grad(set_to_none=True)
        slot = "B" if control["slot"] == "A" else "A"
        persist(folder/"auto", slot, model, state, opt, rng, step, seen, counts)
        write_json(folder/"auto/control.json", dict(control, slot=slot, factual=True))
    if transfer and not control:
        raise RuntimeError("Composition requires an accepted integrated checkpoint")
    if transfer and control.get("transfer_revision", 0) < 2:
        from train.transfer import attach as attach_transfer, fit
        from train.autonomous import persist, write_json
        if not control or not control.get("factual") or stop.exists() or on_battery():
            raise RuntimeError("Composition requires an integrated checkpoint, AC power and no STOP marker")
        if not hasattr(model.workspace, "transfer"):
            attach_transfer(model, opt, state)
        fit(model, folder/"auto/web")
        seen.update(k for k,p in model.named_parameters() if k.startswith("workspace.transfer.") and p.grad is not None)
        opt.zero_grad(set_to_none=True)
        slot = "B" if control["slot"] == "A" else "A"
        persist(folder/"auto", slot, model, state, opt, rng, step, seen, counts)
        write_json(folder/"auto/control.json", dict(control, slot=slot, transfer=True, transfer_revision=2))
    if hasattr(model.workspace, "factual"):
        parameters = dict(model.named_parameters())
        print("integrated parameters", sum(p.numel() for p in parameters.values()), flush=True)
    coach = Coach(root, model, state, opt, rng, tasks, focus, direct_data, interval) if autonomous else None
    begin = True
    attempted = 0
    while not stop.exists() and (not limit or (attempted if autonomous else step) < limit):
        if begin or step % 24 == 0:
            if shutil.disk_usage(folder).free < 6*2**30:
                raise RuntimeError("Less than 6 GiB free, stopping before next cycle")
            tasks.streams.refresh()
            while on_battery() and not stop.exists():
                time.sleep(5)
            if stop.exists():
                break
        if coach and begin:
            coach.begin(step, seen, counts)
            if stop.exists():
                break
        begin = False
        task = CYCLE[step % len(CYCLE)]
        opt.zero_grad(set_to_none=True)
        source, ids = tasks.streams.batch(rng, size=16 if focused else 8,
                                         offsets=counts if focused else None)
        denoise = step % 4 == 3
        text_loss = 0.
        for micro in ids.split(8):
            lm = language_loss(model.core, micro, denoise)
            (lm * (len(micro)/len(ids))).backward()
            text_loss += float(lm.detach()) * len(micro)/len(ids)
        loss = tasks.loss(model, task, rng)
        (.35 * loss).backward()
        extra = {}
        if focused:
            start = counts["supplement_start" if supplement else "focus_start"]
            if reasoning:
                start = counts["reasoning_start"]
            kind = focus.cycle[(step-start) % len(focus.cycle)]
            auxiliary = focus.loss(model, kind, rng, counts)
            (.9 * auxiliary).backward()
            counts["focus/"+kind] += 1
            counts["windows/"+source] += len(ids)
            extra = dict(focus=kind, focus_loss=float(auxiliary.detach()))
        if direct:
            name, (x, labels) = direct_data.batch(step-counts["direct_start"], counts)
            direct_loss = conditioned_loss(model.core, x, labels, direct_data.whitespace)
            (.8 * direct_loss).backward()
            counts["direct/"+name] += len(x)
            extra.update(direct=name, direct_loss=float(direct_loss.detach()))
        if coach:
            lesson = coach.objective(step, counts)
            (.9 * lesson).backward()
            if hasattr(model.workspace, "transfer") and step % 4 == 0:
                from train.transfer import exercises, encode
                prompts, operations = exercises(rng.getrandbits(32), 48)
                scores = model.workspace.transfer.program(encode(prompts, "cuda"))
                program_loss = torch.nn.functional.cross_entropy(scores, torch.tensor(operations, device="cuda"))
                (.1 * program_loss).backward()
                extra["program_loss"] = float(program_loss.detach())
            if getattr(coach, "memory_rows", None):
                from train.factual_memory import rehearse
                memory_loss = rehearse(model.workspace, coach.memory_rows, rng)
                (.15 * memory_loss).backward()
                extra["factual_loss"] = float(memory_loss.detach())
            if coach.active == "web_facts":
                counts["online_batches"] += 1
            if coach.active == "research":
                counts["research_batches"] += 1
            if coach.anchors.rows:
                penalty = coach.anchors.penalty(model.core, step-coach.start)
                (1.5 * penalty).backward()
                extra["retention_kl"] = float(penalty.detach())
            extra.update(cycle=coach.cycle, target=coach.target, practice=coach.active,
                         lesson=float(lesson.detach()))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if len(seen) < len(parameters):
            for name, param in parameters.items():
                if name not in seen and param.grad is not None and param.grad.detach().abs().max() > 0:
                    seen.add(name)
        opt.step()
        if task == "replay":
            model.core.remember(*tasks.pending)
        step += 1
        attempted += 1
        counts[task] += 1
        counts["tokens/"+source] += ids.numel()
        if step <= len(CYCLE) or step % 25 == 0:
            print(json.dumps(dict(step=step, source=source, task=task, loss=float(loss.detach()),
                                  denoise=denoise, text=text_loss, norm=float(norm), **extra,
                                  tensors=len(seen), peak_mib=torch.cuda.max_memory_allocated()//2**20)), flush=True)
        if coach:
            if step-coach.start >= coach.duration or attempted == limit or stop.exists():
                step = coach.finish(step, seen, counts)
                begin = True
            continue
        early = focused and step-start in (48, 240, 960)
        if direct:
            early = step-counts["direct_start"] in (48, 240, 960)
        if early or step % interval == 0 or step == len(CYCLE) or step == limit or stop.exists():
            missing = sorted(parameters.keys()-seen)
            print(json.dumps(dict(checkpoint=step, missing=missing, counts=counts)), flush=True)
            if missing and step >= len(CYCLE)*3:
                raise RuntimeError("Untrained tensors after three complete cycles")
            save(folder, model, state, opt, rng, step, seen, counts)
            publish(model, state, sp, folder/"latest.pt", step)
            print("saved", step, flush=True)
    print("stopped", step, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, default=0)
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--supplement", action="store_true", help="Use additional QA and natural image captions")
    parser.add_argument("--reasoning", action="store_true", help="Include supplemental data and paired reasoning training")
    parser.add_argument("--direct", action="store_true", help="Include reasoning and independent answer updates")
    parser.add_argument("--autonomous", action="store_true",
                        help="Select lessons and gate checkpoints. --until counts attempted updates in this run")
    parser.add_argument("--integrate", action="store_true", help="Warm-start factual memory on the accepted model")
    parser.add_argument("--transfer", action="store_true", help="Learn operations over integrated factual memories")
    args = parser.parse_args()
    if args.until < 0 or args.interval < 1:
        parser.error("Use a nonnegative step limit and positive checkpoint interval")
    root = Path("train/runs")
    with FileLock(root/"private/foundation.lock", timeout=0):
        train(root, args.until, args.interval, args.focused or args.supplement, args.supplement,
              args.reasoning, args.direct, args.autonomous or args.integrate or args.transfer,
              args.integrate, args.transfer)
