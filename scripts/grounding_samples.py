"""One reproducible held-out input per domain with generated and source text separated."""
import argparse
import json
from pathlib import Path
import textwrap

import torch
from PIL import Image, ImageDraw, ImageFont

from data_pipeline.art_stream import ArtStream
from model_core.studio import StudioPCA
from scripts.studio_generate import generate


def capture(path, out):
    state = torch.load(path, weights_only=True, map_location="cpu")
    config = state["settings"]
    model = StudioPCA(config["width"], config["layers"])
    model.load_state_dict(state["model"])
    model.eval()
    data = ArtStream(path.parent.parent / "art-inbox", state["history"], enrich=True)
    root = out / f"step-{state['step']}"
    root.mkdir(exist_ok=True, parents=True)
    examples = {}
    for pixels, _, _, key in data.val:
        domain = data.domains[key]
        if domain in examples:
            continue
        directory = root / domain
        directory.mkdir(exist_ok=True)
        Image.fromarray(pixels.numpy()).save(directory / "input.png")
        source = {"image": pixels.permute(2, 0, 1).float()[None] / 127.5 - 1}
        examples[domain] = dict(source=data.records[key], caption=generate(model, source, directory),
                                description=generate(model, source, directory, describe=True))
    (root / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf8")
    sheet = Image.new("RGB", (890, 64 + 202 * len(examples)), "#101922")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    draw.text((20, 16), f"Step {state['step']}   /   Held-out images and raw model descriptions",
              font=ImageFont.load_default(size=22), fill="white")
    for index, (name, record) in enumerate(examples.items()):
        top = 64 + index * 202
        with Image.open(root / name / "input.png") as image:
            sheet.paste(image.resize((160, 160), Image.Resampling.NEAREST), (20, top))
        draw.text((205, top), f"{name.upper()}    /    Source label", font=font, fill="#6de6ce")
        label = textwrap.shorten(record["source"]["subject"], width=76, placeholder="...")
        draw.text((205, top+24), label, font=font, fill="white")
        draw.text((205, top+56), "PCA output", font=font, fill="#ffc987")
        draw.multiline_text((205, top+80), textwrap.fill(record["description"], width=75),
                            font=font, fill="white", spacing=5)
    sheet.save(root / "descriptions.png")
    print(state["step"], root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    capture(args.checkpoint, args.out)
