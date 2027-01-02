"""Closed-loop lesson selection and two-slot checkpoint promotion for PCA."""
import json
import shutil

import numpy as np
import torch

from data_pipeline.auto_lessons import Lessons
from train.auto_evaluation import evaluate, gate, weakness
from train.focused import answer_loss, contextual_batch, masked_batch
from train.retention_anchors import Anchors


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


def replay_skills(folder, cycle, available, target):
    """Replay regressions with fresh training examples, never validation rows."""
    priorities = {}
    for offset in range(1, min(3, cycle) + 1):
        path = folder/f"cycle-{cycle-offset:06}.json"
        previous = json.loads(path.read_text(encoding="utf8"))
        if previous["accepted"]:
            break
        # The confirmation scores only determine acceptance, never lesson choice.
        for name, old in previous["before"][0].items():
            if name == target or name not in available:
                continue
            new = previous["after"][0][name]
            drop = old["accuracy"]-new["accuracy"]
            rise = (new["loss"]-old["loss"])/(old["loss"]+.1)
            if drop > .04 or rise > .04:
                priorities[name] = max(priorities.get(name, 0), (max(drop, rise))/offset)
    return sorted(priorities, key=priorities.get, reverse=True)[:3]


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
        model.validation_power = state["selection"][2]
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
        if hasattr(self.model.workspace, "factual"):
            from train.factual_memory import curriculum
            self.memory_rows = curriculum(self.folder/"web", cap=5000)
            self.lessons.retained = curriculum(self.folder/"web")
        # Use fresh sampler seeds even when the previous candidate was rolled back.
        seed = 84721 + self.cycle
        self.rng.seed(seed)
        torch.manual_seed(seed)
        self.before = [evaluate(self.model, self.tasks, self.lessons, self.cycle, split, self.dev)
                       for split in (0, 1)]
        skills = {k:v for k,v in self.before[0].items() if k not in ("language", "spans", "memory")}
        self.target = weakness(skills, self.control["recent"])
        self.replay = replay_skills(self.folder, self.cycle, self.before[0], self.target)
        self.anchors = Anchors(self.model, self.lessons, self.tasks.sp, self.target, self.cycle)
        self.rates = [group["lr"] for group in self.opt.param_groups]
        self.scale = .35 if self.replay else .6
        for group in self.opt.param_groups:
            group["lr"] *= self.scale
        self.web = self.lessons.pool.get("web_facts", {}).get(2, [])
        self.research = self.lessons.pool.get("research", {}).get(2, [])
        self.minority = [row for row in self.research if "discovered" not in row[0]
                         and not row[0].startswith("Give the discovery year")]
        self.batches = {}
        for name in [self.target, *self.replay]:
            if name in self.lessons.pool or name in ("arithmetic", "instructions"):
                self.batches[name] = self.lessons.training(name, self.cycle, 4*self.duration)
        print(json.dumps(dict(cycle=self.cycle, baseline=step, target=self.target,
                              lr_scale=self.scale, anchors=len(self.anchors.rows), web_train=len(self.web),
                              diagnostic=skills, replay=self.replay,
                              pools={k:len(v) for k,v in self.batches.items()})), flush=True)

    def objective(self, step, counts):
        task, i = self.target, step-self.start
        if self.research and task != "research" and i % 8 == 3:
            self.active = "research"
            rows = self.rng.sample(self.research, 2) + self.rng.sample(
                self.minority if len(self.minority) >= 2 else self.research, 2)
            return answer_loss(self.model.core, *contextual_batch(self.tasks.sp, rows, "cuda"))
        if self.web and task != "web_facts" and i % 8 == 7:
            self.active = "web_facts"
            rows = self.rng.sample(self.web, 4)
            return answer_loss(self.model.core, *contextual_batch(self.tasks.sp, rows, "cuda"))
        if self.replay and i % 3 == 2:
            task = self.replay[(i//3) % len(self.replay)]
            i //= 3*len(self.replay)
        elif self.replay:
            i -= i//3
        self.active = task
        if task in self.batches:
            batch = self.batches[task]
            rows = [batch[(4*i+j) % len(batch)] for j in range(4)]
            inputs = contextual_batch(self.tasks.sp, rows, "cuda")
            return answer_loss(self.model.core, *inputs)
        if task == "facts":
            ids, starts = self.direct.data["new"]
            ix = self.rng.sample(range(len(ids)), 8)
            return answer_loss(self.model.core, *masked_batch(ids[ix], starts[ix], "cuda"))
        if task in ("reading", "av"):
            return self.tasks.loss(self.model, task, self.rng)
        if task == "spans":
            return self.tasks.loss(self.model, "qa", self.rng)
        if task == "memory":
            from train.factual_memory import rehearse
            return rehearse(self.model.workspace, self.lessons.retained, self.rng)
        if task == "language":
            from train.foundation_tasks import language_loss
            _, ids = self.tasks.streams.batch(self.rng, name="simple")
            return language_loss(self.model.core, ids, False)
        # Preserve a separate sampling position for added image/instruction practice.
        return self.focus.loss(self.model, task, self.rng,
                               {"focus/"+task: self.control["attempts"]+i})

    def finish(self, step, seen, counts):
        from train.foundation import resume
        # Do not compound the trial-specific learning rate on promotion.
        for group, rate in zip(self.opt.param_groups, self.rates, strict=True):
            group["lr"] = rate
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
        report = dict(cycle=self.cycle, target=self.target, replay=getattr(self, "replay", []),
                      lr_scale=self.scale,
                      web_batches=counts.get("online_batches", 0)-prior.get("counts", {}).get("online_batches", 0),
                      parent=self.start, candidate=step,
                      accepted=passed, decisions=decisions, before=self.before, after=after)
        write_json(self.folder/f"cycle-{self.cycle:06}.json", report)
        self.commit(dict(slot=slot, step=step if passed else self.start, cycle=self.cycle+1,
                         factual=prior.get("factual", False),
                         transfer=prior.get("transfer", False),
                         transfer_revision=prior.get("transfer_revision", 0),
                         attempts=prior["attempts"]+step-self.start, accepted=prior["accepted"]+int(passed),
                         recent=(prior["recent"]+[self.target])[-5:], counts=dict(counts)))
        print(json.dumps(dict(cycle=self.cycle, target=self.target, accepted=passed,
                              decisions=decisions, champion=self.control["step"], slot=slot)), flush=True)
        return self.control["step"]
