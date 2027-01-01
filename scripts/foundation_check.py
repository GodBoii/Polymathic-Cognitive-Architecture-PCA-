"""Run the same fixed, small CPU evaluation without competing for training VRAM."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from data_pipeline.omni_batches import Corpus
from model_core.grounded_media import observe, queries
from model_core.inference import Session
from scripts.independent_qa import evaluate, sample
from scripts.language_compare import mismatches, probes
from scripts.grammar_check import score
from train.foundation_tasks import language_loss
from train.landing import score as land, worlds


def held_text(folder):
    rng = random.Random(558)
    batches = {}
    for name in ("challenge", "easy", "math", "science", "docs", "stories", "simple"):
        data = np.memmap(folder/name/"dev.bin", mode="r", dtype="<u2")
        offsets = [rng.randrange(len(data)-128) for _ in range(8)]
        batches[name] = torch.tensor(np.stack([data[i:i+129] for i in offsets]).astype(np.int64))
    return batches


@torch.inference_mode()
def check(root, paths):
    media = Corpus(root/"omni-data", [], count=10, replay=False)
    rows = sample(root, fresh=True)
    wrong = list(mismatches(rows))[:128]
    text = held_text(root/"foundation")
    parent = torch.load(root/"private/foundation/parent.pt", map_location="cpu",
                        weights_only=True, mmap=True)["model"]
    for path in paths:
        with Session(path, device="cpu") as session:
            net = session.model
            meta = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            report = dict(path=path.name, parameters=sum(p.numel() for p in net.parameters()),
                          language_step=session.language_step, foundation_step=meta.get("foundation_step"))
            del meta
            if session.language_step is not None:
                changes = [int(p.ne(parent[k]).sum()) for k,p in net.named_parameters()]
                report.update(changed_tensors=sum(n>0 for n in changes), changed_values=sum(changes))
            report["nll"] = {k: round(float(language_loss(net.core, v, False)), 4) for k,v in text.items()}
            print(json.dumps(report), flush=True)
            measures = {}
            for name in ("speech", "video", "image"):
                task = "scene" if name == "image" else name
                count = min(32, len(media.indices[task][1]))
                x, target, _ = media.batch(task, count, random.Random(84), "cpu", test=True)
                z, _ = observe(net.core, name, x)
                winner = net.match_media(name, z, queries(net, session.sp, name)).argmax(1)
                hits = ((winner[:,None]+1 == target[:,:,0]).any(1) if name=="image" else winner==target)
                measures[name] = [int(hits.sum()), count]
            measures["landing"] = land(net.pilot, worlds()[1], "policy")
            if session.language_step is not None:
                score(net.workspace.language.grammar, probes(), .33)
            print(json.dumps(measures), flush=True)
            print(json.dumps(dict(reading=evaluate(session, rows[:256])[0],
                                  mismatch=evaluate(session, wrong)[0]["accepted"])), flush=True)
        del net, session


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="*")
    root = Path("train/runs")
    check(root, parser.parse_args().paths or [root/"private"/p for p in
          ("pca.pt", "expanded.pt", "foundation/parent.pt", "foundation/latest.pt")])
