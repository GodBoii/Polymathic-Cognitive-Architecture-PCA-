"""Read a live Studio checkpoint on CPU and export conditional predictions."""
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageOps

from data_pipeline.unified_pairs import decode, tokens
from model_core.studio import StudioPCA
from scripts.unified_generate import picture


def image_source(path):
    with Image.open(path) as raw:
        image = ImageOps.pad(raw.convert("RGB"), (64, 64), color="#808080")
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 127.5 - 1


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    settings = state["settings"]
    model = StudioPCA(settings["width"], settings["layers"])
    model.load_state_dict(state["model"])
    return model.eval(), state["step"]


@torch.no_grad()
def generate(model, source, directory, seed=42, describe=False):
    if describe and "image" not in source:
        raise ValueError("Detailed description requires an image")
    torch.manual_seed(seed)
    directory.mkdir(parents=True, exist_ok=True)
    z = model.encode(**source)
    if "image" in source:
        image = source["image"]
        reconstructed = model.flow.expand(model.flow.compress(image))
        picture(reconstructed[0]).save(directory / "reconstructed.png")
        z = model.retrieve(z, torch.tensor([-1]))
    else:
        picture(model.media(z, "image")[0]).save(directory / "direct.png")
        picture(model.flow.sample(z)[0]).save(directory / "flow.png")
    ids = torch.tensor([[1, 4 + ord("#")]] if describe else [[1]])
    for _ in range(225 if describe else 95):
        token = model._decode_text(ids, z, None)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, token), 1)
        if token.item() == 2:
            break
    result = decode(ids[0, 2:] if describe else ids[0])
    (directory / ("details.txt" if describe else "output.txt")).write_text(result, encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--describe", action="store_true", help="Request detailed image description")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--image", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    model, step = load(args.checkpoint)
    source = ({"image": image_source(args.image)} if args.image
              else {"text": tokens(args.text, limit=96)[None]})
    print(step, repr(generate(model, source, args.out, args.seed, args.describe)))
