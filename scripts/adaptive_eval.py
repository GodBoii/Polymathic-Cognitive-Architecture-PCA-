"""Score original holdouts, instruction responses and audiovisual controls."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline.adaptive import Expanded
from data_pipeline.omni_fetch import checksum
from scripts.omni_eval import load, video, language, scenes, speech, detection_counts, legacy


@torch.inference_mode()
def evaluate(path, root, destination, device):
    torch.set_num_threads(2)
    model, meta, step, seconds = load(path, device)
    for name, digest in {**meta["hashes"], **meta["extra"]}.items():
        folder = root if name.startswith("scenes-") or name in meta["hashes"] else root.parent/"next-data"
        if checksum(folder/name) != digest:
            raise ValueError(name)
    corpus = Expanded(root, meta["history"])
    result = dict(step=step, seconds=seconds, parent=meta["parent"], score=meta["best_score"])
    for task in (speech, video, language, scenes, legacy):
        result[task.__name__] = task(model, corpus, device)
        print(task.__name__, json.dumps(result[task.__name__])[:190], flush=True)
    for kind in ("av", "instruction", "scene"):
        ix = corpus.extended[kind][2]
        scores = dict(n=len(ix))
        for start in range(0, len(ix), 8):
            batch = corpus.extra(kind, ix[start:start+8], device)
            if kind == "av":
                wave, frames, labels, text, other = batch
                a, v, s = model.joint_state(wave, frames)
                wrong = model.video_state(other)
                wrong_s = model.encode(image=other[:, 2])
                for name, streams in {"fused": (a,v,s), "video_image": (None,v,s),
                                      "sound": (a,None,None), "image": (None,None,s),
                                      "mismatch": (a,wrong,wrong_s)}.items():
                    state = model.combine(streams)
                    pred = model.word(state.mean(1)).argmax(1)
                    scores[name] = scores.get(name, 0) + int(pred.eq(labels).sum())
                sync = [model.synchrony(torch.cat((a.mean(1),x.mean(1)),1)).flatten() for x in (v, wrong)]
                scores["sync_wins"] = scores.get("sync_wins",0) + int((sync[0]>sync[1]).sum())
                scores["sync_hits"] = scores.get("sync_hits",0) + int((sync[0]>0).sum()+(sync[1]<=0).sum())
            elif kind == "instruction":
                ids, targets = batch
                logits = model.piece_logits(ids[:, :-1])
                cost = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=-100, reduction="sum")
                scores["cost"] = scores.get("cost", 0) + cost.item()
                scores["tokens"] = scores.get("tokens", 0) + int(targets.ne(-100).sum())
            else:
                images, target, text = batch
                _, logits, boxes, _, _ = model.detect(images)
                for key, value in detection_counts(logits, boxes, target).items():
                    scores[key] = scores.get(key, 0) + value
        if kind == "instruction":
            scores["nats"] = scores["cost"] / scores["tokens"]
        result[kind] = scores
        print(kind, scores, flush=True)
    destination.mkdir(exist_ok=True, parents=True)
    (destination/f"eval-{step}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    p.add_argument("--out", type=Path, default=Path("train/runs/adaptive"))
    args = p.parse_args()
    evaluate(args.checkpoint, args.data, args.out, args.device)
