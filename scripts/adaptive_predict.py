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
def predict(path, text, context, output, tokenizer, seed):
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
    response = []
    for _ in range(64):
        token = model.piece_logits(seq)[:, -1].argmax(1)
        if token.item() == 2:
            break
        response.append(token.item())
        seq = torch.cat([seq, token[:, None]], 1)
    answer = sp.decode(response)
    result = dict(step=step, prompt=text, context=context, answer=answer,
                  continuation=language_sample(model, sp, text))
    if len(text.encode()) <= 238:
        tokens = ids([text])
        torch.manual_seed(seed)
        picture(model.synthesize(tokens)[0]).save(output/"image.png")
        torch.manual_seed(seed)
        gif(output/"video.gif", model.synthesize(tokens, video=True)[0])
        save_pcm(output/"sound.wav", speech_signal(model, [text]))
    else:
        result["media_skipped"] = "Prompt exceeds the 238-byte media budget"
    (output/"result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--context", default="")
    p.add_argument("--checkpoint", type=Path, default=Path("train/runs/adaptive/best.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", type=Path, default=Path("train/runs/omni-data/pieces.model"))
    a = p.parse_args()
    predict(a.checkpoint, a.text, a.context, a.out, a.tokenizer, a.seed)
