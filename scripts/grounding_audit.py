"""Compare frozen checkpoints on the same held-out set with same-domain negatives."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.art_stream import ArtStream
from model_core.grounding import calibrated_similarity
from model_core.studio import StudioPCA


def costs(model, z, target):
    x = target[:, :-1]
    logits = model._decode_text(x, z, x.eq(3))
    error = F.cross_entropy(logits.transpose(1, 2), target[:, 1:], ignore_index=3, reduction="none")
    return error.sum(1) / target[:, 1:].ne(3).sum(1)


def retrieval(similarity, text):
    # Any exact duplicate caption is a valid match.
    hits = text[:, None].eq(text[None]).all(2)
    ix = torch.arange(len(text), device=text.device)
    return int(hits[ix, similarity.argmax(1)].sum()), int(hits[similarity.argmax(0), ix].sum())


@torch.no_grad()
def rerank(model, visual, captions):
    """Score a set of captions against each image, correcting for common phrases."""
    n = len(visual)
    rows = torch.arange(n, device=visual.device)
    image, text = torch.cartesian_prod(rows, rows).T
    matrix = -torch.cat([costs(model, visual[i], captions[j])
                         for i, j in zip(image.split(16), text.split(16))]).view(n, n)
    return matrix - matrix.mean(0, keepdim=True)


def shortlist(model, recalled, captions, sim):
    # Fixed disjoint sets. Spread the remainder to avoid singleton groups.
    n = len(captions)
    groups = torch.tensor_split(torch.randperm(n, generator=torch.Generator().manual_seed(42)),
                                (n + 7) // 8)
    results = dict(short_embed=0, short_decoder=0, short_reverse=0)
    for ids in groups:
        ids = ids.to(sim.device)
        text = captions[ids]
        text = text[:, :int(text.ne(3).sum(1).max())]
        scores = rerank(model, recalled[ids], text)
        results["short_embed"] += retrieval(sim[ids][:, ids], text)[0]
        forward, reverse = retrieval(scores, text)
        results["short_decoder"] += forward
        results["short_reverse"] += reverse
    return results


@torch.no_grad()
def domain_score(model, data, indices, device, skip_shortlist=False):
    captions = pad_sequence([data.val[i][1] for i in indices], batch_first=True, padding_value=3).to(device)
    visuals, texts, details, keys = [], [], [], []
    for start in range(0, len(indices), 12):
        batch = indices[start:start+12]
        image, caption, _, _, ids = data.batch(batch, device, validation=True)
        detail = pad_sequence([data.details[data.val[i][-1]] for i in batch],
                              batch_first=True, padding_value=3).to(device)
        visuals.append(model.encode(image=image))
        texts.append(model.features(model.encode(text=caption, mask=caption.ne(3))))
        details.append(model.features(model.encode(text=detail, mask=detail.ne(3))))
        keys.append(ids)
    visual = torch.cat(visuals)
    features = model.features(visual)
    sim = features @ torch.cat(texts).T
    rich = features @ torch.cat(details).T
    i2t, t2i = retrieval(sim, captions)
    calibrated = calibrated_similarity(features, torch.cat(texts))
    calibrated_i2t, calibrated_t2i = retrieval(calibrated, captions)
    ix = torch.arange(len(indices), device=device)
    recalled = model.retrieve(visual, torch.cat(keys))
    wrong = recalled.roll(len(indices) // 2, 0)
    pairs = []
    for part in ix.split(12):
        pairs.append(torch.stack([costs(model, z[part], captions[part]) for z in (recalled, wrong)]))
    right, shifted = torch.cat(pairs, 1)
    return dict(n=len(indices), i2t=i2t, t2i=t2i, rich_i2t=int((rich.argmax(1) == ix).sum()),
                calibrated_i2t=calibrated_i2t, calibrated_t2i=calibrated_t2i,
                most_selected=int(torch.bincount(sim.argmax(1)).max()),
                calibrated_most_selected=int(torch.bincount(calibrated.argmax(1)).max()),
                wins=int((right < shifted).sum()), caption=right.mean().item(),
                shifted=shifted.mean().item(), gap=(shifted-right).mean().item(),
                **({} if skip_shortlist else shortlist(model, recalled, captions, sim)))


def compare(paths, inbox, out, device, skip_shortlist=False):
    data = None
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["settings"]
        if data is None:
            data = ArtStream(inbox, state["history"], enrich=True)
        if list(data.history.items()) != list(state["history"].items()):
            raise ValueError("Different evaluation corpora or ordering")
        model = StudioPCA(cfg["width"], cfg["layers"])
        model.load_state_dict(state["model"])
        model.eval().to(device)
        held = [row[-1] for row in data.val]
        if set(held).intersection(model.ids.tolist()):
            raise ValueError("Validation identity in memory")
        scores = {}
        for domain in sorted(set(data.domains.values())):
            indices = [i for i, key in enumerate(held) if data.domains[key] == domain]
            if len(indices) >= 2:
                scores[domain] = domain_score(model, data, indices, device, skip_shortlist)
        result = dict(checkpoint=path.name, step=state["step"], grounded=bool(cfg.get("grounding")),
                      scores=scores)
        out.mkdir(exist_ok=True, parents=True)
        label = "ground" if result["grounded"] else "baseline"
        (out / f"{label}-{state['step']}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(label, state["step"], {k: sum(row[k] for row in scores.values())
                                     for k in ("n", "i2t", "t2i", "rich_i2t", "wins",
                                               "calibrated_i2t", "calibrated_t2i")}, flush=True)
        del state, model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inbox", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--skip-shortlist", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    compare(args.paths, args.inbox, args.out, args.device, args.skip_shortlist)
