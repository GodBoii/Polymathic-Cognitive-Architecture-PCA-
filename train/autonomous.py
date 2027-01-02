"""Closed-loop lesson selection and two-slot checkpoint promotion for PCA."""
import json
import random
import shutil

import numpy as np
import torch

from data_pipeline.auto_lessons import Lessons
from train.auto_evaluation import evaluate, gate, weakness
from train.focused import answer_loss, contextual_batch, masked_batch


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def current(folder):
    path = folder/"control.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    if data["slot"] not in ("A", "B"):
        raise ValueError("Invalid autonomous checkpoint slot")
    return data


def persist(folder, slot, model, state, opt, rng, step, seen, counts):
    from train.foundation import save, publish
    if shutil.disk_usage(folder).free < 6*2**30:
        raise RuntimeError("Insufficient space for candidate checkpoint")
    directory = folder/slot
    directory.mkdir(exist_ok=True)
    save(directory, model, state, opt, rng, step, seen, counts)
    publish(model, state, model_tokenizer(state), directory/"model.pt", step)


def model_tokenizer(state):
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_proto=state["tokenizer"])


class Coach:
    def __init__(self, root, model, state, opt, rng, tasks, focus, direct, interval):
        self.folder = root/"private/foundation/auto"
        self.folder.mkdir(exist_ok=True)
        self.model, self.state, self.opt, self.rng = model, state, opt, rng
        self.tasks, self.focus, self.direct = tasks, focus, direct
        self.interval = interval
        self.lessons = Lessons(self.folder, tasks.sp)
        with np.load(root/"foundation/direct.npz") as d:
            dev = d["split"] == 1
            self.dev = torch.from_numpy(d["ids"][dev]), torch.from_numpy(d["starts"][dev])
        self.control = current(self.folder)

    def commit(self, data):
        write_json(self.folder/"control.json", data)
        self.control = data

    def begin(self, step, seen, counts):
        if self.control is None:
            persist(self.folder, "A", self.model, self.state, self.opt, self.rng, step, seen, counts)
            self.commit(dict(slot="A", step=step, cycle=0, recent=[], attempts=0, accepted=0))
        if self.control["step"] != step:
            raise ValueError("Checkpoint and controller disagree")
        self.cycle = self.control["cycle"]
        self.start = step
        self.duration = min(64, self.interval) if self.cycle == 0 else self.interval
        self.lessons.refresh(self.cycle)
        # Use fresh sampler seeds even when the previous candidate was rolled back.
        seed = 84721 + self.cycle
        self.rng.seed(seed)
        torch.manual_seed(seed)
        self.before = [evaluate(self.model, self.tasks, self.lessons, self.cycle, split, self.dev)
                       for split in (0, 1)]
        skills = {k:v for k,v in self.before[0].items() if k not in ("language", "spans")}
        self.target = weakness(skills, self.control["recent"])
        self.batch = []
        if self.target in self.lessons.pool or self.target in ("arithmetic", "instructions"):
            self.batch = self.lessons.training(self.target, self.cycle, 4*self.duration)
        print(json.dumps(dict(cycle=self.cycle, baseline=step, target=self.target,
                              diagnostic=skills, training_rows=len(self.batch))), flush=True)

    def objective(self, step, counts):
        task, i = self.target, step-self.start
        if self.batch:
            rows = [self.batch[(4*i+j) % len(self.batch)] for j in range(4)]
            inputs = contextual_batch(self.tasks.sp, rows, "cuda")
            return answer_loss(self.model.core, *inputs)
        if task == "facts":
            ids, starts = self.direct.data["new"]
            ix = self.rng.sample(range(len(ids)), 8)
            return answer_loss(self.model.core, *masked_batch(ids[ix], starts[ix], "cuda"))
        if task == "reading":
            return self.tasks.loss(self.model, "reading", self.rng)
        # Preserve a separate sampling position for added image/instruction practice.
        return self.focus.loss(self.model, task, self.rng,
                               {"focus/"+task: self.control["attempts"]+i})

    def finish(self, step, seen, counts):
        from train.foundation import resume
        after = [evaluate(self.model, self.tasks, self.lessons, self.cycle, split, self.dev)
                 for split in (0, 1)]
        decisions = [gate(a, b, self.target) for a,b in zip(self.before, after, strict=True)]
        passed = all(ok for ok,_ in decisions)
        prior = self.control
        slot = prior["slot"]
        if passed:
            slot = "B" if slot == "A" else "A"
            persist(self.folder, slot, self.model, self.state, self.opt, self.rng, step, seen, counts)
        else:
            self.opt.zero_grad(set_to_none=True)
            restored, _, _ = resume(self.folder/slot/"resume.pt", self.model, self.state, self.opt, self.rng)
            if restored != self.start:
                raise RuntimeError("Failed to restore accepted step")
        report = dict(cycle=self.cycle, target=self.target, parent=self.start, candidate=step,
                      accepted=passed, decisions=decisions, before=self.before, after=after)
        write_json(self.folder/f"cycle-{self.cycle:06}.json", report)
        self.commit(dict(slot=slot, step=step if passed else self.start, cycle=self.cycle+1,
                         attempts=prior["attempts"]+step-self.start, accepted=prior["accepted"]+int(passed),
                         recent=(prior["recent"]+[self.target])[-5:], counts=dict(counts)))
        print(json.dumps(dict(cycle=self.cycle, target=self.target, accepted=passed,
                              decisions=decisions, champion=self.control["step"], slot=slot)), flush=True)
        return self.control["step"]
