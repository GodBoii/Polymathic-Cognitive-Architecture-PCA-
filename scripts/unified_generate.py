"""Export native PCA predictions from one or several sources."""
import argparse
import wave
from pathlib import Path

import torch
from PIL import Image

from data_pipeline.unified_pairs import decode, describe_fields, read_media, tokens
from model_core.config import ModelConfig
from model_core.unified import Geometry, UnifiedPCA


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    settings = state["settings"]
    model = UnifiedPCA(ModelConfig(**settings["config"]), Geometry(**settings["geometry"]))
    model.load_state_dict(state["model"])
    model.caption_fields = settings.get("fields", False)
    model.color_shape = settings.get("color_shape", False)
    return model.eval(), settings["modalities"]


def picture(x):
    rgb = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0)
    return Image.fromarray(rgb.numpy())


def export(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if "text" in result:
        text = decode(result["text"][0])
        (directory / "caption.txt").write_text(text, encoding="utf-8")
        print(repr(text))
    if "image" in result:
        picture(result["image"][0]).save(directory / "image.png")
    if "audio" in result:
        pcm = (result["audio"][0].clamp(-1, 1) * 32767).short().T.numpy()
        with wave.open(str(directory / "audio.wav"), "wb") as f:
            f.setparams((pcm.shape[1], 2, 8000, 0, "NONE", "NONE"))
            f.writeframes(pcm.astype("<i2").tobytes())
    if "video" in result:
        frames = [picture(x) for x in result["video"][0]]
        frames[0].save(directory / "video.gif", save_all=True, append_images=frames[1:],
                       duration=125, loop=0, optimize=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text")
    for key in ("image", "audio", "video"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--outputs", nargs="+", choices=["text", "image", "audio", "video"])
    args = p.parse_args()
    torch.set_num_threads(2)
    model, trained = load(args.checkpoint)
    sources = {}
    if args.text:
        sources["text"] = tokens(args.text)[None]
    for key in ("image", "audio", "video"):
        path = getattr(args, key)
        if path:
            sources[key] = read_media(key, path, model.geometry)[None]
    outputs = args.outputs or [k for k in trained if k not in sources]
    if not sources or not outputs or (set(sources) | set(outputs)) - set(trained):
        p.error(f"Supply sources and outputs covered by this run: {trained}")
    if model.caption_fields and "text" in outputs:
        text = describe_fields(model, sources)[0]
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "caption.txt").write_text(text, encoding="utf-8")
        print(repr(text))
        outputs = [key for key in outputs if key != "text"]
    if outputs:
        export(model.generate(sources, outputs, length=128), args.out)


if __name__ == "__main__":
    main()
