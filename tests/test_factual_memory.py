import unittest
from unittest.mock import patch

import torch
from torch import nn

from model_core.factual_memory import FactualMemory, recall, rephrase
from model_core.topic_decoder import features
from train.factual_memory import loss, prepare


class FactualMemoryTests(unittest.TestCase):
    def test_rephrasing_preserves_subject_without_lookup(self):
        self.assertEqual(rephrase("Who authored The Odyssey?"), "Who wrote The Odyssey?")
        self.assertEqual(rephrase("Which city is Peru's capital?"), "What is the capital of Peru?")
        self.assertEqual(rephrase("What is tin’s chemical symbol?"), "What is the chemical symbol for tin?")
        self.assertIsNone(rephrase("What is capital punishment?"))
        self.assertIsNone(rephrase("Give the protagonist's name."))

    def test_identity_and_shared_gradients(self):
        ws = nn.Module()
        ws.factual = FactualMemory()
        ws.refine = nn.GRUCell(128, 128)
        ix, labels = prepare([("book", "Example", "Writer")], "cpu")
        before, _ = ws.factual(ix, ws.refine)
        torch.testing.assert_close(before, ws.factual.decoder(ix))
        opt = torch.optim.SGD(ws.factual.parameters(), lr=.05)
        loss(ws, ix, labels, features(["Unknown book"])).backward()
        opt.step()
        ws.zero_grad()
        loss(ws, ix, labels).backward()
        self.assertGreater(ws.refine.weight_hh.grad.norm().item(), 0)
        enabled = ws.factual(ix, ws.refine, 3)[0]
        disabled = ws.factual(ix, ws.refine, 0)[0]
        self.assertFalse(torch.equal(enabled, disabled))

    def test_legacy_and_nonfactual_routes(self):
        ws = nn.Module()
        self.assertIsNone(recall(ws, "Who wrote this?"))
        ws.factual = FactualMemory()
        ws.refine = nn.GRUCell(128, 128)
        self.assertIsNone(recall(ws, "Repeat the word river"))
        with patch("builtins.open", side_effect=AssertionError), patch("requests.get", side_effect=AssertionError):
            self.assertEqual(recall(ws, "Who wrote this?"), "Unknown")
