"""Assemble the same unselected scene rows before and after training."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def compare(root, step):
    start = root/"step-0"
    finish = root/f"step-{step}"
    with Image.open(start/"scenes.png") as base, Image.open(finish/"scenes.png") as current:
        out = Image.new("RGB", (1110, 920), "#111b28")
        pen = ImageDraw.Draw(out)
        for col, (label, source, offset) in enumerate([
                ("Reference", base, 0), ("Prior boxes", base, 1),
                ("Updated boxes", current, 1), ("Direct decoder", current, 2),
                ("Flow decoder", current, 3)]):
            x, left = 12 + col*218, 12 + offset*218
            pen.text((x, 14), label, font=ImageFont.load_default(size=17), fill="#8cebd1")
            out.paste(source.crop((left, 46, left+208, 918)), (x, 46))
        out.save(finish/"comparison.png")

    with Image.open(start/"actions.gif") as base, Image.open(finish/"actions.gif") as cur:
        frames = []
        for frame in range(4):
            base.seek(min(frame, base.n_frames-1))
            cur.seek(min(frame, cur.n_frames-1))
            panel = Image.new("RGB", (752, 642), "#111b28")
            draw = ImageDraw.Draw(panel)
            font = ImageFont.load_default(size=16)
            for i, title in enumerate(["Bend", "Run", "Wave"]):
                draw.text((170+192*i, 13), title, font=font, fill="#8cebd1")
            for i, (label, source, top) in enumerate([
                    ("Prior direct", base, 0), ("New direct", cur, 0), ("New flow", cur, 192)]):
                draw.text((12, 124+i*198), label, font=font, fill="white")
                panel.paste(source.crop((0, top, 576, top+192)).convert("RGB"), (165, 40+i*198))
            frames.append(panel)
        frames[0].save(finish/"video-comparison.gif", save_all=True, append_images=frames[1:],
                       loop=0, duration=320, optimize=False)
        frames[1].save(finish/"video-preview.png")

    for n in (0, step):
        scores = json.loads((root/f"eval-{n}.json").read_text())
        print(n, scores["av"], scores["scene"], scores["instruction"]["nats"])
        print("Legacy", {key:sum(row[key] for row in scores["legacy"].values())
                         for key in ("i2t", "t2i", "wins")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", type=int)
    p.add_argument("--root", type=Path, default=Path("train/runs/adaptive"))
    a = p.parse_args()
    compare(a.root, a.step)
