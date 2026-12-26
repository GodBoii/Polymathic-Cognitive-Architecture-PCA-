import contextlib
import io
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from data_pipeline.art_stream import ArtStream
from data_pipeline.museum import publish
from data_pipeline.unified_pairs import tokens
from model_core.studio import StudioPCA
from scripts.studio_generate import generate, load
from train.studio import train


def items(start, n=64):
    for index in range(start, start + n):
        pixels = np.random.default_rng(index).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        yield pixels, dict(id=str(index), license="CC0", caption=f"catalogue {index}",
                           prose="Text for a small test example.")


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, self.threads)

    def test_stream_and_integrity(self):
        path = self.root / "a.npz"
        publish(path, list(items(0)))
        data = ArtStream(self.root)
        self.assertEqual(data.poll(), 1)
        self.assertEqual(data.poll(), 0)
        initial = [x[-1] for x in data.val]
        publish(self.root / "b.npz", list(items(60)))
        self.assertEqual(data.poll(), 1)
        self.assertEqual(len(data.train) + len(data.val), 124)
        self.assertEqual(initial, [x[-1] for x in data.val][:len(initial)])
        self.assertFalse(set(x[-1] for x in data.train) & set(x[-1] for x in data.val))
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            ArtStream(self.root, data.history)

    def test_memory_exclusion_and_overwrite(self):
        model = StudioPCA(32, 2, 2)
        z = torch.randn(1, 32, 32)
        ids = torch.tensor([7])
        torch.testing.assert_close(model.retrieve(z, ids), z)
        model.remember(model.features(z), torch.ones(1, 128), ids)
        torch.testing.assert_close(model.retrieve(z, ids), z)
        self.assertFalse(torch.equal(model.retrieve(z, ids + 1), z))
        model.remember(torch.zeros(2, 128), torch.ones(2, 128), torch.tensor([1, 2]))
        self.assertEqual(model.ids.tolist(), [2, 1])

    def test_losses_gradients_and_sampling(self):
        model = StudioPCA(32, 2)
        publish(self.root / "a.npz", list(items(0)))
        data = ArtStream(self.root)
        data.poll()
        batch = data.batch(range(4), "cpu", rng=random.Random(10))
        loss, _, _ = model(*batch)
        loss.backward()
        for layer in (model.flow.compress[0], model.flow.expand[0], model.flow.velocity[0],
                      model.flow.context[1], model.image_encoder, model.project[1], model.image_head):
            self.assertGreater(layer.weight.grad.norm(), 0)
        z = model.encode(text=tokens("garden")[None])
        output = model.flow.sample(z, 2)
        self.assertEqual(output.shape, (1, 3, 64, 64))
        self.assertTrue(output.isfinite().all())

    def test_resume_replay_and_stop(self):
        publish(self.root / "a.npz", list(items(0)))
        args = Namespace(inbox=self.root, run=self.root / "whole", device="cpu", width=32,
                         layers=2, accum=2, batch=3, lr=0.001, steps=4, every=2, period=0,
                         resume=False, forever=False)
        with contextlib.redirect_stdout(io.StringIO()):
            args.run.mkdir()
            train(args)
            args.run = self.root / "split"
            args.run.mkdir()
            args.steps = 2
            train(args)
            args.resume = True
            train(args)
            first = torch.load(self.root / "whole/latest.pt", weights_only=True)
            second = torch.load(args.run / "latest.pt", weights_only=True)
            for key in ("model", "optimizer", "cpu"):
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
            self.assertEqual(first["sampler"], second["sampler"])
            (args.run / "STOP").touch()
            train(args)
            model, step = load(args.run / "latest.pt")
            self.assertEqual(step, 4)
            self.assertEqual(model.cursor.item(), 24)
            generate(model, {"text": tokens("landscape")[None]}, self.root)
            self.assertTrue((self.root / "flow.png").exists())
