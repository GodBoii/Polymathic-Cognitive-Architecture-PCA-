"""Render fixed, unselected samples and score motion and image conditioning."""
import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont
import sentencepiece as spm
import torch

from data_pipeline.adaptive import Expanded
from data_pipeline.grid_words import WORDS as SPOKEN
from data_pipeline.omni_media import WORDS, DIGITS
from scripts.omni_eval import load
from scripts.omni_samples import (byte_decode, draw_boxes, gif, ids, language_sample,
                                  picture, save_pcm, speech_signal)


def scene_sheet(model, data, root):
    pixels, target, text = data.batch("scene", 4, random.Random(42), "cpu", test=True)
    z, logits, boxes, _ = model.scene(pixels)
    direct = model.high_resolution(model.encode(text=text, mask=text.ne(3)))
    torch.manual_seed(42)
    generated = model.synthesize(text)
    sheet = Image.new("RGB", (884, 920), "#111b28")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(["Reference", "Predicted boxes", "Direct from text", "Flow from text"]):
        draw.text((12+218*col, 14), label, font=ImageFont.load_default(size=17), fill="#8cebd1")
    for i, original in enumerate(pixels):
        images = [draw_boxes(original, target[i, :, 0], target[i, :, 1:]),
                  draw_boxes(original, logits[i].argmax(1), boxes[i]), picture(direct[i]), picture(generated[i])]
        for col, im in enumerate(images):
            sheet.paste(im.resize((208,208), Image.Resampling.LANCZOS), (12+col*218, 46+i*218))
        picture(generated[i]).save(root / f"scene-{i}.png")
    sheet.save(root/"scenes.png")
    return byte_decode(model, z, length=128)


@torch.inference_mode()
def render(path, base, out):
    torch.set_num_threads(2)
    model, meta, step, _ = load(path)
    data = Expanded(base, meta["history"], replay=False)
    root = out/f"step-{step}"
    root.mkdir(exist_ok=True, parents=True)
    report = dict(step=step, parent=meta["parent"], scene_captions=scene_sheet(model, data, root))
    sp = spm.SentencePieceProcessor(model_file=str(base/"pieces.model"))
    prompts = ["The weather today is", "She opened the door and", "The sound of the train",
               "Question: What is the capital of France?\nAnswer:",
               "Question: Give three examples of fruit.\nAnswer:",
               "Context: The ball is in a blue box.\nQuestion: Where is the ball?\nAnswer:"]
    report["text"] = {q:language_sample(model, sp, q) for q in prompts}
    # First example of every label from final speakers, independent of prediction.
    rows = [next(i for i in data.extended["av"][2] if int(data.av_labels[i]) == k) for k in range(8)]
    wave, frames, labels, text, _ = data.extra("av", rows, "cpu")
    mixed = model.combine(model.joint_state(wave, frames))
    report["audiovisual"] = dict(reference=SPOKEN, predicted=[SPOKEN[i] for i in model.word(
        mixed.mean(1)).argmax(1).tolist()], transcript=byte_decode(model, mixed, 12))
    save_pcm(root/"words.wav", speech_signal(model, SPOKEN))
    save_pcm(root/"digits.wav", speech_signal(model, DIGITS))
    action = ids(WORDS)
    torch.manual_seed(42)
    clips = model.synthesize(action, video=True)
    direct = model.media(model.encode(text=action, mask=action.ne(3)), "video")
    indices = [0,4,8]
    gif(root/"actions.gif", torch.cat([torch.cat([direct[i] for i in indices], 3),
                                       torch.cat([clips[i] for i in indices], 3)], 2))
    video, label, _ = data.batch("video", 10, random.Random(42), "cpu", test=True)
    for name, prediction in (("flow", clips[label]), ("direct", direct[label])):
        report[name] = dict(motion=prediction.diff(dim=1).abs().mean().item(),
                            frame_mae=(prediction-video).abs().mean().item(),
                            shifted_mae=(prediction.roll(1,0)-video).abs().mean().item())
    report["target_motion"] = video.diff(dim=1).abs().mean().item()
    # Hold random noise fixed when permuting prompts on 64 held-out scenes.
    errors = []
    for i in range(0, 64, 8):
        ix = data.indices["scene"][1][i:i+8]
        image, _, text = data.batch("scene", 8, random.Random(42), "cpu", True, ix)
        torch.manual_seed(42+i)
        pred = model.synthesize(text)
        torch.manual_seed(42+i)
        other = model.synthesize(text.roll(1,0))
        errors.append([(pred-image).square().mean().item(), (other-image).square().mean().item(),
                       (pred-other).abs().mean().item()])
    report["image_flow_64"] = dict(zip(("mse","shifted_mse","change"), torch.tensor(errors).mean(0).tolist()))
    (root/"predictions.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(root, report["image_flow_64"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    p.add_argument("--out", type=Path, default=Path("train/runs/adaptive"))
    args = p.parse_args()
    render(args.path, args.data, args.out)
