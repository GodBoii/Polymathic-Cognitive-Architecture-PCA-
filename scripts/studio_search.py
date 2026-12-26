"""Return labelled training references, never presented as generated output."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.art_stream import ArtStream
from data_pipeline.unified_pairs import tokens
from model_core.grounding import calibrated_similarity
from model_core.studio import StudioPCA
from scripts.studio_generate import image_source
from scripts.unified_generate import picture


@torch.no_grad()
def search(args):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    cfg = state["settings"]
    model = StudioPCA(cfg["width"], cfg["layers"])
    model.load_state_dict(state["model"])
    model.eval().to(args.device)
    corpus = ArtStream(args.inbox, state["history"], enrich=True)
    indices = corpus.by_domain[args.domain]
    if len(indices) < 2:
        raise ValueError("At least two reference records required")
    pictures, phrases = [], []
    for start in range(0, len(indices), 16):
        rows = [corpus.train[i] for i in indices[start:start+16]]
        pixels = torch.stack([x[0] for x in rows]).permute(0, 3, 1, 2).to(args.device).float() / 127.5 - 1
        text = pad_sequence([x[1] for x in rows], batch_first=True, padding_value=3).to(args.device)
        pictures.append(model.features(model.encode(image=pixels)))
        phrases.append(model.features(model.encode(text=text, mask=text.ne(3))))
    images, texts = torch.cat(pictures), torch.cat(phrases)
    # Center the query on the training gallery, without validation data.
    if args.image:
        query = model.features(model.encode(image=image_source(args.image).to(args.device)))
        scores = calibrated_similarity(torch.cat([images.mean(0, keepdim=True), query]), texts)[1] * 2
    else:
        query = model.features(model.encode(text=tokens(args.text, 226)[None].to(args.device)))
        scores = calibrated_similarity(images, torch.cat([texts.mean(0, keepdim=True), query]))[:, 1] * 2
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for rank, i in enumerate(scores.topk(min(len(indices), 5)).indices.tolist(), 1):
        pixels, _, _, key = corpus.train[indices[i]]
        picture(pixels.permute(2, 0, 1).float() / 127.5 - 1).save(args.out / f"reference-{rank}.png")
        results.append(dict(rank=rank, similarity=scores[i].item(), **corpus.records[key]))
    (args.out / "references.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(json.dumps([x["subject"][:100] for x in results]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inbox", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--domain", choices=["photos", "art", "books", "science", "patents"], required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--image", type=Path)
    torch.set_num_threads(2)
    search(p.parse_args())
