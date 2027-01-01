import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from data_pipeline.grammar import contrasts, variations
from data_pipeline.meaning_pairs import encode
from model_core.event_bridge import bind, restore_event
from model_core.semantic_loop import Meaning


class GrammarTests(unittest.TestCase):
    def test_expansion_preserves_parent_before_training(self):
        parent = Meaning().eval()
        expanded = Meaning(grammar=True).eval()
        expanded.load_state_dict({**expanded.state_dict(), **parent.state_dict()})
        x = torch.tensor([encode(*bind("Ali ran.", "Ali ran before Kim."))])
        for before, after in zip(parent(x), expanded(x), strict=True):
            torch.testing.assert_close(before, after)
        expanded(x)[0].sum().backward()
        gradient = expanded.context[-1].weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_both_checkpoint_formats(self):
        with TemporaryDirectory() as directory:
            for name, grammar in [("varied.pt", False), ("grammar.pt", True)]:
                original = Meaning(grammar=grammar)
                torch.save(original.state_dict(), Path(directory) / name)
                loaded = restore_event(Path(directory), "cpu", name)
                self.assertFalse(loaded.training)
                self.assertEqual(loaded.context is not None, grammar)
                torch.testing.assert_close(loaded.state_dict(), original.state_dict())

    def test_held_out_pairs_are_distinct_after_binding(self):
        def key(q, pos, neg):
            return tuple(tuple(encode(*bind(q, text))[0]) for text in (pos, neg))

        training = {key(*row) for _, *row in contrasts()}
        training.update(key(*row) for row in variations())
        for _, q, pos, neg in contrasts(held_out=True):
            pair = key(q, pos, neg)
            self.assertNotEqual(*pair)
            self.assertNotIn(pair, training)
            self.assertNotIn(pair[::-1], training)
