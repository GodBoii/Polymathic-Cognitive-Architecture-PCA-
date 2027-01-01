import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from data_pipeline.foundation import document, partition
from model_core.omni import ObjectReader
from train.foundation import CYCLE
from train.foundation_tasks import Streams, pilot_loss
from train.landing import Pilot, worlds


class FoundationTests(unittest.TestCase):
    def test_dedup_and_science_labels(self):
        self.assertEqual(partition("A brown dog."), partition(" a  BROWN dog. "))
        row = dict(question="Which?", choices=dict(label=["1", "2"], text=["yes", "no"]),
                   answerKey="2")
        self.assertEqual(document("challenge", row), "Question: Which?\nAnswer: no")

    def test_stream_publication_and_size_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            shard = folder/"science"
            shard.mkdir()
            with self.assertRaises(ValueError):
                Streams(folder)
            for split in ("train", "dev"):
                np.arange(300, dtype="<u2").tofile(shard/f"{split}.bin")
            ready = shard/"ready.json"
            ready.write_text(json.dumps(dict(tokens=dict(train=300, dev=300))))
            self.assertEqual(len(Streams(folder).streams["science"]["train"]), 300)
            ready.write_text(json.dumps(dict(tokens=dict(train=301, dev=300))))
            with self.assertRaises(ValueError):
                Streams(folder)

    def test_backbone_unfreezes(self):
        reader = ObjectReader(64, False).eval()
        pixels = torch.randn(2, 3, 128, 128)
        self.assertFalse(next(reader.backbone.parameters()).requires_grad)
        reader.requires_grad_(True)
        reader(pixels)[1].square().mean().backward()
        self.assertGreater(next(reader.backbone.parameters()).grad.abs().sum().item(), 0)

    def test_curriculum_and_landing_gradient(self):
        required = {"qa", "recall", "actions", "calendar", "scene", "speech", "video",
                    "documents", "spatial", "av", "pilot", "grammar", "replay", "mnli",
                    "qnli", "direction", "temporal", "causal", "span", "multilingual",
                    "reading", "instruction"}
        self.assertEqual(set(CYCLE), required)
        pilot = Pilot()
        pilot_loss(pilot, worlds()[0]).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in pilot.parameters()))
