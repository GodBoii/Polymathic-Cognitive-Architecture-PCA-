"""Train a separate evidence reader without modifying the multimodal checkpoint."""
import json
from pathlib import Path
import random

import numpy as np
import sentencepiece as spm
import torch
from torch.nn import functional as F

from model_core.reader import Reader, batch, features, span


def corpus(root):
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    with np.load(root/"knowledge/examples.npz") as data:
        ix = np.flatnonzero(data["language"] == "reading")
        ids, starts, parts = data["ids"][ix], data["starts"][ix], data["split"][ix]
    groups = [[], [], []]
    for row, start, part in zip(ids, starts, parts):
        seq = row.tolist()
        prompt = sp.decode(seq[:start])
        passage, question = prompt.removeprefix("Context: ").rsplit(" Question: ", 1)
        answer = sp.decode(seq[start:seq.index(2)])
        x, q, tokens = features(passage, question.removesuffix(" Answer:"))
        offsets = [(t.start(), t.end()) for t in tokens]
        begin = passage.find(answer)
        first = next((i for i,(a,_) in enumerate(offsets) if a == begin), -1)
        last = next((i for i,(_,b) in enumerate(offsets) if b == begin+len(answer)), -1)
        if part == 0 and (first < 0 or last < first or last-first >= 32):
            continue
        groups[part].append((torch.tensor(x), torch.tensor(q), (first,last), passage, offsets, answer))
    return groups


@torch.inference_mode()
def evaluate(model, rows, device):
    model.eval()
    hits = [0]*4
    adaptive = reads = 0
    for i in range(0, len(rows), 64):
        chunk = rows[i:i+64]
        history = model(*batch(chunk, device))
        active = torch.ones(len(chunk), dtype=torch.bool, device=device)
        for k, logits in enumerate(history):
            if k:
                delta = (logits.softmax(-1)-history[k-1].softmax(-1)).abs().sum(-1).amax(1)
                done = active & ((delta <= .08) | (k == len(history)-1))
                active &= ~done
                selected = done.tolist()
            else:
                selected = [False]*len(chunk)
            for row, (a,b), final in zip(chunk, span(logits).tolist(), selected):
                _, _, _, text, offsets, answer = row
                correct = text[offsets[a][0]:offsets[b][1]] == answer
                hits[k] += correct
                if final:
                    adaptive += correct
                    reads += k+1
    return dict(n=len(rows), exact=hits, adaptive=adaptive, reads=reads/len(rows))


def train(root):
    torch.manual_seed(71)
    torch.set_num_threads(2)
    rng = random.Random(71)
    device = "cuda"
    train_rows, dev, test = corpus(root)
    print(len(train_rows), len(dev), len(test), flush=True)
    model = Reader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    path = root/"recovery/reader.pt"
    path.parent.mkdir(exist_ok=True)
    best = -1
    for epoch in range(6):
        model.train()
        rng.shuffle(train_rows)
        hard = []
        for i in range(0, len(train_rows), 64):
            rows = train_rows[i:i+64]
            if len(hard) >= 8:
                rows += rng.sample(hard, 8)
            y = torch.tensor([r[2] for r in rows], device=device)
            opt.zero_grad(set_to_none=True)
            history = model(*batch(rows, device))
            losses = [F.cross_entropy(h.flatten(0,1), y.flatten(), reduction="none").view(-1,2).mean(1)
                      for h in history]
            loss = .7*losses[-1].mean()+.3*torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            # Replay verified mistakes from the original examples only.
            errors = span(history[-1].detach()[:64]).ne(y[:64]).any(1).tolist()
            hard.extend(row for row, error in zip(rows[:64], errors) if error)
        report = evaluate(model, dev, device)
        print(json.dumps(dict(epoch=epoch+1, dev=report)), flush=True)
        if report["adaptive"] > best:
            best = report["adaptive"]
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    model.load_state_dict(torch.load(path, weights_only=True))
    print(json.dumps(dict(test=evaluate(model, test, device))))


if __name__ == "__main__":
    train(Path("train/runs"))
