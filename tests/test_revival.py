import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from model_core import ModelConfig, build_model
from model_core.addressed_workspace import AddressedWorkspace
from train import train_step
from train.muon import _orthogonalize_newton_schulz
from data_pipeline.build_clean_splits import fingerprints
from data_pipeline import build_multimodal_manifest


def tiny(kind="three_phase", steps=2):
    return build_model(ModelConfig(
        architecture_kind=kind, vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2,
        n_layers=2, max_seq_len=16, ffn_dim=64, imagination_num_latents=4,
        imagination_steps=steps, imagination_update_scale=.12, image_patch_size=4,
    ))


class Revival(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_causal_batch_and_initialization(self):
        model = tiny().eval()
        x = torch.randint(64, (2, 10))
        out = model(x, labels=x, return_router_stats=True)
        self.assertAlmostEqual(out["imagination_stats"]["self_attn_gate"], .12, places=6)
        self.assertLess(out["logits"].std(), .35)
        changed = x.clone()
        changed[1] = 0
        changed[0, 6:] = 0
        torch.testing.assert_close(out["logits"][0, :6], model(changed)["logits"][0, :6])
        out["loss"].backward()
        q, k, _ = model.token_to_latent.in_proj_weight.grad.chunk(3)
        self.assertGreater(min(q.norm(), k.norm()), 1e-7)

    def test_bypass_and_leak_guard(self):
        model = tiny(steps=0)
        x = torch.randint(64, (2, 6))
        with patch.object(model.latent_self_attn, "forward", side_effect=AssertionError):
            self.assertTrue(torch.isfinite(model(x, labels=x)["loss"]))
        model.cfg.three_phase_causal_latent_workspace = False
        with self.assertRaises(ValueError):
            model(x, labels=x)

    def test_missing_modalities_and_padding(self):
        m = tiny("multimodal_pca").eval()
        x = torch.randint(64, (2, 5))
        mask = torch.ones_like(x)
        mask[:, -1] = 0
        image = torch.randn(2, 3, 8, 8)
        kwargs = dict(attention_mask=mask, decoder_input_ids=x.clone(),
                      decoder_attention_mask=mask, pixel_values=image,
                      media_present={"pixel_values": torch.tensor([True, False])})
        first = m(x, **kwargs)["logits"]
        x[:, -1] = 0
        image[1] = 99
        torch.testing.assert_close(first, m(x, **kwargs)["logits"])

    def test_caption_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.wav").touch()
            (root / "a.txt").write_text("chirping")
            out = root / "index.jsonl"
            with patch.object(sys, "argv", ["build", "--input-root", tmp, "--output", str(out),
                                            "--include-text-only"]):
                build_multimodal_manifest.main()
            row = json.loads(out.read_text())
            self.assertEqual(row["target_text"], "chirping")
            self.assertNotIn("chirping", row["text"])

    def test_span_filter(self):
        rows = np.arange(144, dtype=np.uint16).reshape(2, 72)
        rows[1, 23:55] = rows[0, 3:35]
        hashes = fingerprints(rows)
        self.assertEqual(hashes[0, 3], hashes[1, 23])
        self.assertNotEqual(hashes[0, 4], hashes[1, 24])

    def test_rotary_offset(self):
        from attention_modules.gqa_rope.rope import RotaryEmbedding, apply_rotary_pos_emb
        rope = RotaryEmbedding(8, 16)
        cos, sin = rope(3, torch.device("cpu"), torch.float32, torch.tensor([[5, 6, 7]]))
        x = torch.randn(1, 1, 3, 8)
        rotated, _ = apply_rotary_pos_emb(x, x, cos, sin)
        torch.testing.assert_close(x.norm(dim=-1), rotated.norm(dim=-1))
        with self.assertRaises(ValueError):
            rope(1, torch.device("cpu"), torch.float32, torch.tensor([[16]]))

    def test_media_boundary(self):
        from data_pipeline.multimodal_dataset_loader import _resolve_path
        root = Path.cwd()
        with self.assertRaises(ValueError):
            _resolve_path("../outside.jpg", root, root)
        self.assertEqual(_resolve_path("image.jpg", root, root), root / "image.jpg")

    def test_muon_shapes(self):
        for x in (torch.randn(12, 32), torch.randn(32, 12)):
            z = x / (x.norm() + 1e-6)
            torch.testing.assert_close(_orthogonalize_newton_schulz(x, steps=1),
                                       1.5*z - .5*(z @ z.T @ z))

    def test_adaptive_reads(self):
        model = AddressedWorkspace(3, 3, 2)
        with torch.no_grad():
            model.address.weight.copy_(torch.eye(5, 48)*10)
        x = torch.tensor([[0, 1, 2, 3], [2, 1, 2, 3]])
        logits, counts = model.adaptive(x)
        self.assertEqual(counts.tolist(), [3, 1])
        torch.testing.assert_close(logits, model(x))

    def test_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "rows.npy", np.arange(8*16, dtype=np.uint16).reshape(8, 16) % 64)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(config=dict(seq_len=16), shards=[dict(path="rows.npy")])))
            def run(name, steps, resume=False):
                args = ["train", "--steps", str(steps), "--schedule-steps", "5",
                        "--train-manifest", str(manifest), "--checkpoint-dir", str(root/name)]
                args += ("--device cpu --precision fp32 --optimizer muon --vocab-size 64 "
                         "--architecture-kind three_phase --d-model 32 --n-layers 2 --n-heads 4 "
                         "--seq-len 6 --dropout 0.1 --grad-accum-steps 1 --ffn-dim 64").split()
                path = root/name/"last.pt"
                if resume:
                    args.extend(["--resume", str(path)])
                with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                    train_step.main()
                return torch.load(path, weights_only=True)
            full = run("full", 5)
            run("split", 2)
            resumed = run("split", 5, True)
            self.assertEqual(full["optimizer_types"], ["Muon", "AdamW"])
            torch.testing.assert_close(full["model_state"], resumed["model_state"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
