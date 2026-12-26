"""Render raw predictions side by side from a single frozen checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from data_pipeline.unified_pairs import tokens
from scripts.studio_generate import generate, load

PROMPTS = ("Painting river landscape oil on canvas", "A bicycle parked beside a tree",
           "Diagram of a planet orbiting the sun", "A page of printed text", "The weather today is")


def gallery(checkpoint, out, baseline=None):
    model, step = load(checkpoint)
    root = out / f"step-{step}"
    root.mkdir(parents=True, exist_ok=True)
    columns = [(root, step)]
    if baseline is not None:
        columns.insert(0, (out / f"step-{baseline}", baseline))
    sheet = Image.new("RGB", (360 + 304 * len(columns), 84 + len(PROMPTS) * 148), "#101922")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 15) if Path("DejaVuSans.ttf").exists() else ImageFont.load_default(size=16)
    draw.text((16, 16), "PCA    /    Text to image", font=font, fill="#6de6ce")
    draw.text((16, 42), "Same prompts and noise seed", font=font, fill="#c9d3dc")
    for j, (_, number) in enumerate(columns):
        x = 360 + j * 304
        draw.text((x, 16), f"Step {number}", font=font, fill="#6de6ce")
        for offset, name in [(0, "Direct"), (144, "Flow")]:
            draw.text((x + offset, 42), name, font=font, fill="#c9d3dc")
    outputs = {}
    for i, prompt in enumerate(PROMPTS):
        directory = root / str(i)
        outputs[prompt] = generate(model, {"text": tokens(prompt)[None]}, directory)
        y = 80 + 148 * i
        draw.text((16, y + 48), prompt, fill="white", font=font)
        for j, (folder, _) in enumerate(columns):
            for offset, name in [(0, "direct"), (144, "flow")]:
                with Image.open(folder / str(i) / f"{name}.png") as image:
                    sheet.paste(image.resize((128, 128), Image.Resampling.NEAREST),
                                (360 + 304 * j + offset, y))
    sheet.save(root / "comparison.png")
    (root / "predictions.json").write_text(json.dumps(outputs, indent=2), encoding="utf8")
    print(step, json.dumps(outputs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--baseline", type=int, help="Compare an earlier gallery in the output directory")
    args = p.parse_args()
    torch.set_num_threads(2)
    gallery(args.checkpoint, args.out, args.baseline)
