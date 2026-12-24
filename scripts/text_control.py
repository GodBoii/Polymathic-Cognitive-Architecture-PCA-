"""Compare clean_local PCA with a similarly sized decoder and a matched frequency model."""
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core import ModelConfig, build_model
from model_core.three_phase_model import EncoderBlock
from data_pipeline.dataset_loader import create_packed_dataloader
from scripts.launch_pretrain import build_train_cmd
from train.train_step import parse_args, build_schedulers, build_optimizers, make_model_config
import numpy as np


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=.02)
        nn.init.normal_(self.pos.weight, std=.02)
        self.layers = nn.ModuleList(EncoderBlock(cfg) for _ in range(4))
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, ids):
        x = self.embed(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        for layer in self.layers:
            x = layer(x, None, causal=True)
        scores = self.norm(x[:, :-1]) @ self.embed.weight.T
        return nn.functional.cross_entropy(scores.flatten(0, 1), ids[:, 1:].flatten())


def main():
    torch.set_num_threads(4)
    preset = json.loads(Path("train/presets/clean_local.json").read_text())
    sys.argv = build_train_cmd(Path("train/train_step.py"), 120, preset, None)[1:]
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = make_model_config(args)
    pca = build_model(cfg)
    checkpoint = torch.load(args.checkpoint_dir/"last.pt", map_location="cpu", weights_only=True)
    if checkpoint["step"] != args.steps or checkpoint["model_config"] != cfg.to_dict():
        raise ValueError("Expected the default completed clean_local checkpoint")
    pca.load_state_dict(checkpoint["model_state"])
    pca.to(device).eval()
    direct = Decoder(cfg).to(device)
    optimizer = build_optimizers(direct, args)[0]
    scheduler = build_schedulers([optimizer], args)[0]
    counts = torch.ones(cfg.vocab_size, dtype=torch.float64)
    loader = create_packed_dataloader(args.train_manifest, args.micro_batch_size,
                                      sample_seq_len=args.seq_len, seed=args.seed, pin_memory=False)
    for _, batch in zip(range(args.steps), loader):
        x = batch["input_ids"]
        counts += torch.bincount(x[:, 1:].flatten(), minlength=cfg.vocab_size)
        optimizer.zero_grad(set_to_none=True)
        loss = direct(x.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(direct.parameters(), args.clip_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    direct.eval()
    results = dict(device=device, params=sum(p.numel() for p in direct.parameters()))
    with torch.no_grad():
        for split in ("eval", "test"):
            loader = create_packed_dataloader(args.eval_manifest.parent.parent/split/"manifest.json",
                                              args.eval_batch_size, sample_seq_len=args.seq_len,
                                              random_crop=False, shuffle=False, pin_memory=False)
            rows = []
            for _, batch in zip(range(args.eval_batches), loader):
                ids = batch["input_ids"]
                unigram = -(counts/counts.sum()).log()[ids[:, 1:]].mean()
                x = ids.to(device)
                rows.append([float(unigram), float(direct(x)), float(pca(x, labels=x)["loss"])])
            results[split] = dict(zip(("unigram", "decoder", "pca"), np.mean(rows, axis=0).tolist()))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
