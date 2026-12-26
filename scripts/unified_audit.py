"""Recompute controls on the original digit split and render model predictions."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from data_pipeline.unified_pairs import digits, fingerprint, tokens
from scripts.unified_generate import load, picture
from train.unified import evaluate


@torch.no_grad()
def audit(checkpoint):
    model, kinds = load(checkpoint)
    train, val = digits(model.geometry, "audio" in kinds)
    settings = torch.load(checkpoint, map_location="cpu", weights_only=True)["settings"]
    if fingerprint((train, val)) != settings["data"]:
        raise ValueError("This audit requires the bundled digits dataset")
    x, y = train["image"], train["text"][:, 1] - 52
    test, labels = val["image"], val["text"][:, 1] - 52
    classifier = LogisticRegression(max_iter=1000).fit(x[:, 0].flatten(1).numpy(), y.numpy())
    means = torch.stack([x[y == n].mean(0) for n in range(10)])
    text = torch.stack([tokens(str(n)) for n in range(10)])
    pred = model.generate({"text": text}, ["image"])["image"]
    results = dict(parameters=sum(p.numel() for p in model.parameters()),
                   logistic=classifier.score(test[:, 0].flatten(1).numpy(), labels.numpy()),
                   global_mse=(test - x.mean(0)).square().mean().item(),
                   class_mse=(test - means[labels]).square().mean().item(),
                   generated_predictions=classifier.predict(pred[:, 0].flatten(1).numpy()).tolist(),
                   **evaluate(model, val, 32))
    model.cfg.imagination_steps = 0
    results["bypass_at_inference"] = evaluate(model, val, 32)
    print(json.dumps(results, indent=2))
    strip = Image.new("RGB", (10 * 84, 80))
    for i, image in enumerate(pred):
        strip.paste(picture(image).resize((80, 80), Image.Resampling.NEAREST), (84 * i, 0))
    strip.save(checkpoint.parent / "digits.png")
    (checkpoint.parent / "audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    torch.set_num_threads(2)
    audit(parser.parse_args().checkpoint)
