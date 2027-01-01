"""Data-specific losses for every PCA branch. Each call trains one microbatch."""
import json
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline import trajectories
from data_pipeline.continual import Curriculum
from data_pipeline.omni_fetch import checksum
from model_core.semantic_loop import objective as inference_loss
from train.joint import mix, objective, prepare
from train.landing import worlds, transition
from train.language import answers, replay
from train.multitask import action_loss, date_loss, doc_loss, documents
from train.semantic_loop import dataset
from train.workspace import examples


class Streams:
    def __init__(self, folder):
        self.folder = folder
        self.streams = {}
        self.refresh()

    def refresh(self):
        for path in sorted(self.folder.glob("*/ready.json")):
            name = path.parent.name
            if name in self.streams:
                continue
            info = json.loads(path.read_text())
            streams = {}
            for split, length in info["tokens"].items():
                data = np.memmap(path.parent/f"{split}.bin", mode="r", dtype="<u2")
                if len(data) != length or length < 257:
                    raise ValueError(f"Invalid token stream {path}")
                streams[split] = data
            self.streams[name] = streams
            print("available", name, info["tokens"], flush=True)
        if not self.streams:
            raise ValueError("Prepare text with data_pipeline.foundation first")

    def batch(self, rng, name=None, split="train", size=8, offsets=None):
        if name is None:
            weights = [math.sqrt(len(v["train"])) for v in self.streams.values()]
            name = rng.choices(list(self.streams), weights=weights)[0]
        data = self.streams[name][split]
        if offsets is None:
            starts = [rng.randrange(len(data)-128) for _ in range(size)]
        else:
            from train.focused import traversal
            starts = [129*i for i in traversal(len(data)//129, size, offsets["windows/"+name], 442)]
        ids = np.stack([data[i:i+129] for i in starts]).astype(np.int64)
        return name, torch.from_numpy(ids).cuda()


def language_loss(core, ids, denoise):
    if not denoise:
        return core.task("language", ids)["subword"]
    # Supply a corrupted source to the encoder and predict clean tokens causally.
    mask = torch.rand_like(ids, dtype=torch.float32) < .25
    mask[:, 1] = True
    source = ids.masked_fill(mask, 0)
    scores = core.piece_logits(ids[:, :-1], core.question_memory(source))
    return F.cross_entropy(scores.transpose(1, 2), ids[:, 1:], reduction="none")[mask[:, 1:]].mean()


def pilot_loss(pilot, pool):
    states = pool[torch.randint(len(pool), (96,), device=pool.device)]
    active = torch.ones(len(states), dtype=torch.bool, device=pool.device)
    steps = []
    for _ in range(9):
        logits, value = pilot(states)
        policy = torch.distributions.Categorical(logits=logits)
        action = policy.sample()
        states, reward, done = transition(states, action)
        steps.append((active, policy.log_prob(action), value, reward, done))
        active = active & ~done
    returns = loss = 0.
    for valid, logp, value, reward, done in reversed(steps):
        returns = reward + .97 * (~done) * returns
        error = returns - value
        loss += ((.5*error.square() - logp*error.detach()) * valid).mean()
    return loss


class Tasks:
    def __init__(self, root, state, sp):
        self.sp = sp
        self.scale = state["contrast"]["scale"]
        self.streams = Streams(root/"foundation")
        self.rows, self.dev, _ = examples(root, sp)
        self.semantic = dataset(root/"meaning", False, "cpu")
        self.semantic["grammar"] = replay()
        self.docs = documents(root, 0, state["parent"])
        self.years = torch.tensor([[int(r[1][:4])-1500, int(r[2][:4])-1500]
                                   for r in state["dates"]], device="cuda")
        schema, self.actions, _ = trajectories.load(root/"private", "cuda")
        if schema != state["schema"]:
            raise ValueError("Trajectory vocabulary changed")
        self.pool = worlds()[0].cuda()
        history = {p.name: checksum(p) for p in sorted((root/"art-inbox").glob("*.npz"))}
        self.media = Curriculum(root/"omni-data", history)
        print("media", self.media.counts(), "extra", {k: len(v[0]) for k,v in self.media.extended.items()},
              "art", len(self.media.old.train), "QA", len(self.rows), flush=True)

    def loss(self, model, task, rng):
        core = model.core
        if task in self.semantic:
            data = self.semantic[task]
            i = rng.randrange(0, len(data[0])-127, 2 if task == "grammar" else 1)
            x, y, groups = (v[i:i+128].cuda() for v in data)
            return inference_loss(*model.workspace.language.grammar(x), y, groups)
        if task == "qa":
            rows = mix(rng.sample(self.rows, 8), 0, 8, 4)
            loss = objective(*answers(model, self.sp, rows, self.scale))
            # The span reader consumes position zero. Also align the full forward
            # question state with the matching passage, using in-batch negatives.
            x, q, _, _, _ = prepare(rows[:8], self.sp, "cuda")
            encoded = model.reader.question(model.reader.embed(q))[0]
            query = encoded[torch.arange(len(q), device=q.device), q.ne(0).sum(1)-1, :48]
            passage = model.reader.embed(x[..., 0]).sum(1)
            logits = F.normalize(query) @ F.normalize(passage).T / .1
            return loss + .1*F.cross_entropy(logits, torch.arange(len(q), device=q.device))
        if task == "recall":
            rows = rng.sample(self.rows, 12)
            def pad(seqs):
                return pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=3).cuda()
            prompt = pad([self.sp.encode("Question: "+q+"\nAnswer:", add_bos=True) for _,q,_ in rows])
            labels = pad([self.sp.encode(a, add_eos=True) for _,_,a in rows])
            return model.recall(prompt, labels)
        if task == "documents":
            return doc_loss(model, self.sp, rng.sample(self.docs, 32), "cuda")
        if task == "actions":
            return action_loss(model, self.actions)
        if task == "calendar":
            # Pairwise subtraction cancels the intercept. Anchor the same head
            # to absolute chronology as well, in centuries relative to 1900.
            ix = torch.randint(len(self.years), (128,), device="cuda")
            x = model.calendar.entity(ix)
            year = model.earlier(model.workspace.refine(x, x)).flatten()
            return date_loss(model, self.years) + .05*F.smooth_l1_loss(year, (self.years[ix, 0]-400)/100)
        if task == "pilot":
            return pilot_loss(model.pilot, self.pool)
        if task in ("scene", "speech", "video"):
            inputs = self.media.batch(task, 3, rng, "cuda")
            kind = "image" if task == "scene" else task
            loss = model.media_loss(self.sp, kind, *inputs)
            if task == "speech":
                audio = inputs[0][:, None, 2048:3072]
                audio_state = core.encode(audio=audio)
                loss = loss + F.mse_loss(core.media(audio_state, "audio"), audio)
            return loss + .3*sum(core.task(task, inputs).values())
        if task == "replay":
            terms, memory = core.task(task, self.media.sample(task, rng, "cuda"))
            self.pending = memory
            return sum(terms.values())
        if task == "av":
            inputs = self.media.extra("av", rng.sample(self.media.extended["av"][0], 3), "cuda")
        else:
            inputs = self.media.sample(task, rng, "cuda")
        return sum(core.task(task, inputs).values())
