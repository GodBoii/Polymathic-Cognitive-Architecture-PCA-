import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from PIL import Image

from data_pipeline.unified_pairs import decode, describe_fields, field_views, manifest, read_media, tokens
from model_core.unified import Geometry, UnifiedPCA
from scripts.unified_generate import export, load
from train.unified import config, fields, train


class UnifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(17)
        self.model = UnifiedPCA(config(width=32))
        self.text = torch.stack([tokens("ab"), tokens("cd")])
        self.media = {k: torch.rand(2, *s) * 2 - 1 for k, s in self.model.shapes.items()}

    def test_gradients_both_ways(self):
        losses = self.model({"text": self.text}, self.media)
        for k, x in self.media.items():
            losses[k].backward(retain_graph=True)
            self.assertGreater(getattr(self.model, k + "_head").weight.grad.norm(), 0)
            self.assertGreater(self.model.queries[k].grad.norm(), 0)
            self.model.zero_grad()
            self.model({k: x}, {"text": self.text})["text"].backward()
            encoder = "video_frame_encoder" if k == "video" else k + "_encoder"
            for layer in (getattr(self.model, encoder), self.model.source_to_latent.out_proj,
                          self.model.latent_self_attn.out_proj, self.model.lm_head):
                self.assertGreater(layer.weight.grad.norm(), 0)

    def test_mask_causality_and_mixed_input(self):
        self.model.eval()
        changed = self.text.clone()
        changed[:, -1] = 55
        mask = self.text.ne(2)
        z = self.model.encode(text=self.text, mask=mask, **self.media)
        other = self.model.encode(text=changed, mask=mask, **self.media)
        torch.testing.assert_close(z, other)
        a = self.model._decode_text(self.text, z, None)
        b = self.model._decode_text(changed, z, None)
        torch.testing.assert_close(a[:, :-1], b[:, :-1])
        with self.assertRaises(ValueError):
            self.model.encode(text=self.text, mask=mask & False)

    def test_geometry_and_missing_targets(self):
        with self.assertRaises(ValueError):
            UnifiedPCA(config(), Geometry(side=7))
        with self.assertRaises(ValueError):
            self.model.encode(image=self.media["image"][:, :, :-1])
        with self.assertRaises(ValueError):
            self.model({"text": self.text}, {"audio": self.media["audio"][:1]})
        with self.assertRaises(ValueError):
            self.model({"text": self.text}, {})

    def test_field_invariance(self):
        x = self.media["image"]
        color, shape = field_views(x)
        torch.testing.assert_close(color, field_views(x.roll(1, -1))[0])
        torch.testing.assert_close(shape, field_views(x.roll(1, 1))[1])
        with self.assertRaises(ValueError):
            fields(self.text)

    def test_file_roundtrip(self):
        self.assertEqual(decode(tokens("नमस्ते PCA")), "नमस्ते PCA")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y = self.model.generate({"text": self.text}, self.media.keys())
            export(y, root)
            for key, filename in zip(self.media, ("image.png", "audio.wav", "video.gif")):
                x = read_media(key, root / filename, Geometry())
                torch.testing.assert_close(x, y[key][0], rtol=0, atol=0.005)

    def test_manifest_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root / "pairs.jsonl"
            rows = []
            for i in range(6):
                filename = f"{i}.png"
                Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(root / filename)
                rows.append(dict(split="train" if i < 4 else "val", text="red " + "x" * i,
                                 image=filename))
            path.write_text("\n".join(map(json.dumps, rows)))
            args = Namespace(threads=1, seed=6, side=8, width=32, refine=1, batch=3,
                             manifest=path, device="cpu", lr=0.001, steps=4, every=4,
                             run=root / "whole", resume=False, init=None, forever=False)
            train(args)
            args.run = root / "split"
            args.steps = 2
            train(args)
            args.resume = True
            train(args)
            a, b = [torch.load(root / name / "latest.pt", weights_only=True)
                    for name in ("whole", "split")]
            self.assertEqual(b["step"], 4)
            for key in ("model", "optimizer", "cpu"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            args.batch = 2
            with self.assertRaisesRegex(ValueError, "batch"):
                train(args)
            args.run = root / "views"
            args.resume = False
            args.color_shape = True
            rows[0]["text"] = "red zero"
            path.write_text("\n".join(map(json.dumps, rows)))
            train(args)
            model, _ = load(args.run / "latest.pt")
            self.assertTrue(model.caption_fields and model.color_shape)
            self.assertEqual(len(describe_fields(model, {"image": self.media["image"]}, 4)), 2)
            args.resume = True
            args.color_shape = False
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                train(args)
            rows[-1]["image"] = "0.png"
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                manifest(path, Geometry())
            rows[-1]["image"] = "../outside.png"
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "outside"):
                manifest(path, Geometry())
