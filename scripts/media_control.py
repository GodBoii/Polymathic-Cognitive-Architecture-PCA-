"""Check grounding on synthetic images with a constant prompt and withheld targets."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core import ModelConfig, build_model


def images(n):
    labels = torch.arange(n) % 4
    colors = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 0.]])
    pixels = colors[labels, :, None, None] + .15*torch.randn(n, 3, 8, 8)
    return pixels, labels


def main():
    torch.set_num_threads(4)
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        model = build_model(ModelConfig(architecture_kind="multimodal_pca", vocab_size=16,
                            d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=16,
                            ffn_dim=64, imagination_num_latents=4, image_patch_size=4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)

        def forward(pixels, target=None):
            prompt = torch.tensor([[1, 4, 2]]).expand(len(pixels), -1)
            decoder = prompt[:, :1]
            if target is not None:
                decoder = torch.cat([decoder, target[:, None]+8], dim=1)
            return model(input_ids=prompt, decoder_input_ids=decoder,
                         labels=decoder if target is not None else None, pixel_values=pixels)

        for _ in range(100):
            pixels, y = images(32)
            optimizer.zero_grad(set_to_none=True)
            forward(pixels, y)["loss"].backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pixels, y = images(512)
            results = {"seed": seed}
            for key, x in (("correct", pixels), ("shuffled", pixels[torch.randperm(len(y))]),
                           ("blank", torch.zeros_like(pixels))):
                scores = forward(x)["logits"][:, 0]
                results[key] = float((scores.argmax(-1) == (y+8)).float().mean())
            print(json.dumps(results))


if __name__ == "__main__":
    main()
