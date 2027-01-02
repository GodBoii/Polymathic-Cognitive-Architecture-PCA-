"""Fit an optional, self-contained neural short-answer head from corroborated records."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from filelock import FileLock

from data_pipeline.topic_research import ROOT, TEMPLATES, recent, group
from model_core.topic_decoder import TopicDecoder, features, targets
from train.language import atomic


def split_rows(records):
    train, transfer, unseen = [], [], []
    for kind, prompts in TEMPLATES.items():
        rows = [r for r in records if r["kind"]==kind and r["agreed"] and len(r["value"].encode()) < 40]
        rows.sort(key=lambda r: hashlib.sha256(r["subject"].encode()).digest())
        known = [r for r in rows if group(r)>=2][:96]
        novel = [r for r in rows if group(r)<2][:24]
        for record in known:
            for template in prompts[:3]:
                train.append((template.format(s=record["subject"]), record["value"], kind))
            transfer.append((prompts[3].format(s=record["subject"]), record["value"], kind))
        unseen.extend((prompts[3].format(s=r["subject"]), r["value"], kind) for r in novel)
    return train, transfer, unseen


def scores(net, rows):
    result = Counter()
    for (question, value, kind), (answer, _) in zip(rows, net.answer([r[0] for r in rows]), strict=True):
        result[kind+"_total"] += 1
        result[kind+"_correct"] += int(answer == value)
    return dict(result)


def fit(folder=ROOT):
    torch.random.default_generator.manual_seed(523)
    torch.set_num_threads(2)
    with FileLock(folder/"fit.lock", timeout=0):
        train, transfer, unseen = split_rows(recent(folder))
        if len(transfer) < 20 or not unseen:
            raise ValueError("Insufficient verified examples")
        net = TopicDecoder()
        ids = features([q for q, _, _ in train])
        labels = targets([a for _, a, _ in train])
        opt = torch.optim.AdamW(net.parameters(), lr=.004, fused=False, foreach=False)
        print("training", len(train), "transfer", len(transfer), "unseen", len(unseen), flush=True)
        for step in range(400):
            ix = torch.randint(len(train), (48,))
            pred = net(ids[ix])
            loss = F.cross_entropy(pred.transpose(1,2), labels[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if (step+1)%100==0:
                print(step+1, float(loss.detach()), flush=True)
        net.eval()
        metrics = {k:scores(net,v) for k,v in (("train",train),("transfer",transfer),("unseen",unseen))}
        print(json.dumps(metrics), flush=True)
        out = folder/"topic-head.pt"
        if out.exists():
            old = TopicDecoder()
            old.load_state_dict(torch.load(out, weights_only=True, map_location="cpu")["weights"])
            parent = scores(old.eval(), transfer)
            if sum(v for k,v in metrics["transfer"].items() if k.endswith("_correct")) < sum(
                    v for k,v in parent.items() if k.endswith("_correct")):
                print("Keeping previous head", flush=True)
                return
        atomic(dict(weights=net.state_dict(), metrics=metrics), out)


def update(folder):
    """Run only on a new catalog snapshot, isolated from the GPU sampler."""
    stamp = folder/"fit.json"
    source = folder/"topics.json"
    if not source.exists():
        return
    revision = source.stat().st_mtime_ns
    if stamp.exists() and json.loads(stamp.read_text())["revision"] == revision:
        return
    if len(recent(folder)) < 40:
        return
    with torch.random.fork_rng(devices=[]):
        fit(folder)
    tmp = stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(revision=revision)))
    tmp.replace(stamp)


if __name__ == "__main__":
    fit()
