"""Run any short prompt through the adaptive checkpoint without touching GPU training."""
import argparse
import json
from pathlib import Path

import sentencepiece as spm
import torch

from scripts.omni_eval import load
from scripts.omni_samples import ids, gif, language_sample, save_pcm, speech_signal
from scripts.unified_generate import picture


@torch.inference_mode()
def predict(path, text, context, output, tokenizer, seed, recovery=False):
    torch.set_num_threads(2)
    model, meta, step, _ = load(path)
    if not meta.get("adaptive"):
        raise ValueError("Expected a checkpoint from train.adaptive")
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    prompt = ("Context: " + context + "\n" if context else "") + "Question: " + text + "\nAnswer:"
    if len(sp.encode(prompt, add_bos=True)) > 192 or not text.strip():
        raise ValueError("Use a nonempty question with up to 192 prompt tokens")
    output.mkdir(parents=True, exist_ok=True)
    seq = torch.tensor([sp.encode(prompt, add_bos=True)])
    memory = model.question_memory(seq) if meta.get("continual") else None
    response = []
    for _ in range(64):
        token = model.piece_logits(seq, memory)[:, -1].argmax(1)
        if token.item() == 2:
            break
        response.append(token.item())
        seq = torch.cat([seq, token[:, None]], 1)
    answer = sp.decode(response)
    result = dict(step=step, prompt=text, context=context, answer=answer,
                  continuation=language_sample(model, sp, text))
    if recovery:
        from scripts.ask import answer as grounded_answer
        result["original_answer"] = result["answer"]
        result["evidence"] = grounded_answer(text, context, legacy=True)
        result["answer"] = result["evidence"]["answer"]
    if len(text.encode()) <= 238:
        tokens = ids([text])
        if meta.get("continual"):
            from data_pipeline.spatial import caption, voxels
            heads = model.construct(tokens).split((3, 2, 7, 7, 7), -1)
            scene = torch.stack([h.argmax(1) for h in heads], 1)
            result["primitive"] = caption(scene[0].tolist())
            points = voxels(scene)[0].nonzero().tolist()
            (output/"primitive.obj").write_text(
                "".join(f"v {x} {y} {z}\n" for x,y,z in points) +
                "".join(f"p {i+1}\n" for i in range(len(points))), encoding="ascii")
        torch.manual_seed(seed)
        picture(model.synthesize(tokens)[0]).save(output/"image.png")
        torch.manual_seed(seed)
        gif(output/"video.gif", model.synthesize(tokens, video=True)[0])
        save_pcm(output/"sound.wav", speech_signal(model, [text]))
        if recovery:
            from data_pipeline.omni_fetch import checksum
            from scripts.omni_samples import invert_spectrum
            from train.media_residual import Correction, direct
            weights = torch.load("train/runs/recovery/media.pt", map_location="cpu", weights_only=True)
            if checksum(path) != weights["parent"]:
                raise ValueError("Media corrections belong to a different checkpoint")
            result["direct_corrections"] = []
            for kind in ("speech","scene","video"):
                base, z = direct(model, kind, tokens)
                # The action residual regressed on the independent clips.
                if kind == "scene" and kind in weights["heads"]:
                    result["direct_corrections"].append(kind)
                    head = Correction(meta["width"],kind)
                    head.load_state_dict(weights["heads"][kind])
                    base = head.eval()(base,z)
                if kind == "speech":
                    save_pcm(output/"direct.wav", invert_spectrum(model,base))
                elif kind == "scene":
                    picture(base[0]).save(output/"direct.png")
                else:
                    gif(output/"direct.gif",base[0])
    else:
        result["media_skipped"] = "Prompt exceeds the 238-byte media budget"
    (output/"result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--context", default="")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--tokenizer", type=Path, default=Path("train/runs/omni-data/pieces.model"))
    a = p.parse_args()
    path = a.checkpoint or Path("train/runs/continual/latest.pt" if a.recovery else "train/runs/adaptive/best.pt")
    predict(path, a.text, a.context, a.out, a.tokenizer, a.seed, a.recovery)
