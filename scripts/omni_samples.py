"""Generate predictions directly from one Omni checkpoint and preserve unedited outputs."""
import argparse
import json
from pathlib import Path
import random
import wave

from PIL import Image, ImageDraw, ImageFont
import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.objects import NAMES
from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_media import DIGITS, WORDS
from data_pipeline.unified_pairs import decode, tokens
from scripts.omni_eval import load, corners
from scripts.unified_generate import picture


def ids(strings):
    return pad_sequence([tokens(t, limit=240) for t in strings], batch_first=True, padding_value=3)


def speech_signal(model, texts, iterations=32):
    return invert_spectrum(model, model.sound_spectrum(ids(texts)), iterations)


def invert_spectrum(model, spectrum, iterations=32):
    # Deterministic Griffin-Lim phase reconstruction from predicted log magnitudes.
    mag = spectrum.clamp(max=5).expm1()
    phase = torch.rand(mag.shape, generator=torch.Generator().manual_seed(42)) * 6.283185307
    spec = torch.polar(mag, phase)
    for _ in range(iterations):
        signal = torch.istft(spec, 256, 128, window=model.window, length=6144)
        phase = torch.stft(signal, 256, 128, window=model.window, return_complex=True).angle()
        spec = torch.polar(mag, phase)
    return signal


def save_pcm(path, waves):
    signal = waves / waves.abs().amax(1, keepdim=True).clamp_min(1e-5) * .5
    joined = torch.cat([torch.cat([x, torch.zeros(1600)]) for x in signal])
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        f.writeframes((joined * 32767).short().numpy().astype("<i2").tobytes())


def draw_boxes(image, classes, boxes):
    canvas = picture(image).resize((256, 256), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(canvas)
    for label, box in zip(classes, corners(boxes)):
        if not int(label):
            continue
        x1, y1, x2, y2 = (box * 255).round().int().tolist()
        draw.rectangle((x1, y1, x2, y2), outline="#23fac6", width=2)
        name = NAMES[int(label)-1]
        top = max(0, y1-15)
        draw.rectangle((x1, top, x1+len(name)*8+5, top+15), fill="#0b2421")
        draw.text((x1+2, top), name, fill="white", font=ImageFont.load_default(size=12))
    return canvas


def object_samples(model, data, out):
    images, target, text = data.batch("scene", 4, random.Random(42), "cpu", test=True)
    z, logits, boxes, _ = model.scene(images)
    labels = logits.argmax(2)
    canvas = Image.new("RGB", (808, 1124), "#0e1724")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for x, label in enumerate(("Annotation", "Predicted boxes", "From annotation text")):
        draw.text((16+264*x, 12), label, font=font, fill="#99ebe4")
    generated = model.high_resolution(model.encode(text=text, mask=text.ne(3)))
    captions = byte_decode(model, z, 128)
    for i, image in enumerate(images):
        y = 42 + i * 270
        canvas.paste(draw_boxes(image, target[i, :, 0], target[i, :, 1:]), (12, y))
        canvas.paste(draw_boxes(image, labels[i], boxes[i]), (276, y))
        canvas.paste(picture(generated[i]).resize((256, 256), Image.Resampling.NEAREST), (540, y))
        picture(generated[i]).save(out / f"scene-{i}.png")
    canvas.save(out / "objects.png")
    return [dict(annotation=decode(t), generated=c, classes=[NAMES[int(k)-1] for k in row if k])
            for t, c, row in zip(text, captions, labels)]


def byte_decode(model, z, length=64):
    result = torch.ones(len(z), 1, dtype=torch.long)
    done = torch.zeros(len(z), dtype=torch.bool)
    for _ in range(length):
        token = model._decode_text(result, z, None)[:, -1].argmax(1)
        result = torch.cat([result, token[:, None]], 1)
        done |= token.eq(2)
        if done.all():
            break
    return [decode(row) for row in result]


def language_sample(model, sp, prompt, length=64):
    ids = torch.tensor([sp.encode(prompt, add_bos=True)])
    result = []
    for _ in range(length):
        token = model.piece_logits(ids[:, -128:])[:, -1].argmax(1)
        if token.item() == 2:
            break
        result.append(token.item())
        ids = torch.cat((ids, token[:, None]), 1)
    return sp.decode(result)


def gif(path, images):
    sequence = [picture(frame).resize((frame.shape[-1]*3, frame.shape[-2]*3), Image.Resampling.NEAREST) for frame in images]
    sequence[0].save(path, save_all=True, append_images=sequence[1:], loop=0, duration=240, optimize=False)


@torch.inference_mode()
def generate(checkpoint, root, output):
    model, meta, step, seconds = load(checkpoint)
    data = Corpus(root, meta["history"], len(meta["hashes"])-4, replay=False)
    out = output / f"step-{step}"
    out.mkdir(exist_ok=True, parents=True)
    sp = spm.SentencePieceProcessor(model_file=str(root / "pieces.model"))
    prompts = ["The weather today is", "She opened the door and", "The sound of the train"]
    report = dict(step=step, seconds=seconds, text={p: language_sample(model, sp, p) for p in prompts})
    report["objects"] = object_samples(model, data, out)
    action = ids(WORDS)
    frames = model.media(model.encode(text=action, mask=action.ne(3)), "video")
    for i, clip in enumerate(frames):
        gif(out / f"action-{i}.gif", clip)
    gif(out / "actions.gif", torch.cat([frames[0], frames[4], frames[8]], dim=3))
    report["actions"] = WORDS
    sounds = speech_signal(model, DIGITS)
    save_pcm(out / "digits.wav", sounds)
    report["sound_prompts"] = DIGITS
    wav, label, _ = data.batch("speech", 8, random.Random(42), "cpu", test=True)
    state = model.audio_state(model.spectrum(wav))
    report["speech"] = dict(actual=label.tolist(), predicted=model.speech_class(state.mean(1)).argmax(1).tolist(),
                            transcribed=byte_decode(model, state, 12))
    video, classes, _ = data.batch("video", 10, random.Random(42), "cpu", test=True)
    features = model.video_state(video)
    report["video"] = dict(actual=classes.tolist(), predicted=model.action(features.mean(1)).argmax(1).tolist(),
                           captions=byte_decode(model, features, 24))
    original = ["Painting river landscape oil on canvas", "A bicycle parked beside a tree",
                "Diagram of a planet orbiting the sun", "A page of printed text", "The weather today is"]
    text = ids(original)
    lang = model.encode(text=text, mask=text.ne(3))
    direct = model.media(lang, "image")
    for i in range(len(text)):
        torch.manual_seed(42)
        picture(direct[i]).save(out / f"direct-{i}.png")
        picture(model.flow.sample(lang[i:i+1])[0]).save(out / f"flow-{i}.png")
    report["original_prompts"] = dict(zip(original, byte_decode(model, lang, 95)))
    (out / "predictions.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--data", type=Path, default=Path("train/runs/omni-data"))
    p.add_argument("--out", type=Path, default=Path("train/runs/omni"))
    a = p.parse_args()
    torch.set_num_threads(2)
    generate(a.path, a.data, a.out)
