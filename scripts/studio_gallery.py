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


def gallery(checkpoint, out):
    model, step = load(checkpoint)
    root = out / f"step-{step}"
    root.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (660, 60 + len(PROMPTS) * 148), "#101922")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 15) if Path("DejaVuSans.ttf").exists() else ImageFont.load_default(size=16)
    for x, title in [(16, f"PCA    /    Step {step}"), (360, "Direct"), (510, "Flow")]:
        draw.text((x, 16), title, font=font, fill="#6de6ce")
    outputs = {}
    for i, prompt in enumerate(PROMPTS):
        directory = root / str(i)
        outputs[prompt] = generate(model, {"text": tokens(prompt)[None]}, directory)
        y = 56 + 148 * i
        draw.text((16, y + 48), prompt, fill="white", font=font)
        for x, name in [(360, "direct"), (510, "flow")]:
            with Image.open(directory / f"{name}.png") as image:
                sheet.paste(image.resize((128, 128), Image.Resampling.NEAREST), (x, y))
    sheet.save(root / "comparison.png")
    (root / "predictions.json").write_text(json.dumps(outputs, indent=2), encoding="utf8")
    print(step, json.dumps(outputs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    gallery(args.checkpoint, args.out)
