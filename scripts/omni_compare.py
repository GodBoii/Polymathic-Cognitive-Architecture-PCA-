"""Compare saved outputs without modifying the model or selecting favorable samples."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


def acoustic_features(waves):
    scale = waves.abs().amax(1, keepdim=True).clamp_min(1e-5)
    spec = torch.stft(waves / scale, 256, 128, window=torch.hann_window(256),
                      return_complex=True).abs().log1p()
    return torch.nn.functional.avg_pool2d(spec.unsqueeze(1), (4, 3)).flatten(1)


def classify(prototypes, waves):
    return torch.cdist(acoustic_features(waves), prototypes).argmin(1)


def sound_control(data, folders):
    with np.load(data / "speech.npz") as audio:
        waves = torch.from_numpy(audio["waves"])
        labels = torch.from_numpy(audio["labels"])
        held = torch.from_numpy(audio["held"])
    prototypes = torch.stack([acoustic_features(waves[(labels == i) & ~held]).mean(0)
                              for i in range(10)])
    results = {"held_correct": int(classify(prototypes, waves[held]).eq(labels[held]).sum()),
               "held_total": int(held.sum())}
    for folder in folders:
        with wave.open(str(folder / "digits.wav")) as f:
            samples = torch.from_numpy(np.frombuffer(f.readframes(f.getnframes()),
                                                      dtype="<i2").astype(np.float32))
        predictions = classify(prototypes, samples.reshape(10, 7744)[:, :6144])
        results[folder.name] = dict(predictions=predictions.tolist(),
                                    correct=int(predictions.eq(torch.arange(10)).sum()))
    return results


def scene_panel(folders, out):
    size = 204
    sheet = Image.new("RGB", (4 * (size + 10) + 22, 4 * (size + 10) + 64), "#101a27")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, label in enumerate(["Reference", "Early predictions", "One-hour predictions", "Generated from text"]):
        draw.text((16 + i*(size+10), 16), label, fill="#89eadd", font=font)
    with Image.open(folders[-2] / "objects.png") as early, Image.open(folders[-1] / "objects.png") as final:
        for row in range(4):
            y = 42 + row*270
            for col, (source, x) in enumerate(((final, 12), (early, 276), (final, 276), (final, 540))):
                cell = source.crop((x, y, x+256, y+256))
                sheet.paste(cell.resize((size, size), Image.Resampling.LANCZOS),
                            (16+col*(size+10), 46+row*(size+10)))
    sheet.save(out / "object-comparison.png")


def media_panel(folders, out):
    # Use actual exported GIF pixels at each of the four frame positions.
    sheet = Image.new("RGB", (3*204+26, 3*224+46), "#101a27")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    frames = []
    clips = []
    for index, folder in enumerate(folders):
        clip = Image.open(folder / "actions.gif")
        clips.append(clip)
        draw.text((16 + index*204, 12), folder.name, fill="#89eadd", font=font)
    for row, label in enumerate(["Bend", "Run", "Wave"]):
        draw.text((16, 38 + row*224), label, fill="white", font=font)
    for t in range(4):
        frame = sheet.copy()
        for i, clip in enumerate(clips):
            clip.seek(min(clip.n_frames-1, t))
            for row in range(3):
                tile = clip.convert("RGB").crop((192*row, 0, 192*(row+1), 192))
                frame.paste(tile, (16 + i*204, 61 + row*224))
        frames.append(frame)
    for clip in clips:
        clip.close()
    frames[0].save(out / "action-comparison.gif", save_all=True, append_images=frames[1:],
                   duration=320, loop=0, optimize=False)


def compare(root, data, steps):
    folders = [root / f"step-{n}" for n in steps]
    if len(steps) != 3:
        raise ValueError("Supply initialization, interim and timed steps")
    sounds = sound_control(data, folders)
    (root / "sound-control.json").write_text(json.dumps(sounds, indent=2), encoding="utf8")
    scene_panel(folders, root)
    media_panel(folders, root)
    print(json.dumps(sounds))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", type=int, nargs=3)
    p.add_argument("--root", type=Path, default=Path("train/runs/omni"))
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    args = p.parse_args()
    torch.set_num_threads(2)
    compare(args.root, args.data, args.steps)
