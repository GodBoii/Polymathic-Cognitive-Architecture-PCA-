"""Score a frozen checkpoint against exactly the shards it has seen, on CPU."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.art_stream import ArtStream
from model_core.studio import StudioPCA


@torch.no_grad()
def evaluate(path, inbox):
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = state["settings"]
    model = StudioPCA(cfg["width"], cfg["layers"])
    model.load_state_dict(state["model"])
    model.eval()
    data = ArtStream(inbox, state["history"])
    count = len(data.val)
    if any(x[-1] in model.ids for x in data.val):
        raise ValueError("Validation identity in episodic store")
    visual, text, ids = [], [], []
    for i in range(0, count, 16):
        batch = data.batch(range(i, min(i + 16, count)), "cpu", validation=True)
        images, captions = batch[:2]
        visual.append(model.encode(image=images))
        text.append(model.encode(text=captions, mask=captions.ne(3)))
        ids.append(batch[-1])
    vision = torch.cat(visual)
    language = torch.cat(text)
    recall = model.retrieve(vision, torch.cat(ids))
    correct = 0
    totals = {}
    for i in range(0, count, 16):
        ix = torch.arange(i, min(i + 16, count))
        shifted = (ix + count // 2) % count
        image, caption, prefix, target, _ = data.batch(ix.tolist(), "cpu", validation=True)
        similarity = model.features(vision[ix]) @ model.features(language).T
        correct += int((similarity.argmax(1) == ix).sum())
        direct = model.media(language[ix], "image")
        # The same starting noise isolates changes due to the text condition.
        torch.manual_seed(42 + i)
        flow = model.flow.sample(language[ix])
        torch.manual_seed(42 + i)
        wrong = model.flow.sample(language[shifted])
        metrics = dict(caption=model.language(recall[ix], caption),
                       caption_shifted=model.language(recall[shifted], caption),
                       caption_bypass=model.language(vision[ix], caption),
                       prose=model.language(model.encode(text=prefix, mask=prefix.ne(3)), target),
                       direct_mse=(direct - image).square().mean(),
                       direct_shifted_mse=(model.media(language[shifted], "image") - image).square().mean(),
                       flow_mse=(flow - image).square().mean(),
                       flow_shifted_mse=(wrong - image).square().mean(),
                       flow_change=(flow - wrong).abs().mean(),
                       codec_mae=(model.flow.expand(model.flow.compress(image)) - image).abs().mean())
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0) + value.item() * len(ix)
    return dict(step=state["step"], train=len(data.train), validation=count,
                shards=len(data.history), retrieval_hits=correct,
                **{k: round(v / count, 7) for k, v in totals.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inbox", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args.checkpoint, args.inbox), allow_nan=False))
