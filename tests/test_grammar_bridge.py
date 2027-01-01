import unittest

import torch

from data_pipeline.meaning_pairs import encode, index
from model_core.grammar_bridge import LanguageWorkspace, windows
from model_core.workspace import Deliberation


class GrammarBridgeTests(unittest.TestCase):
    def test_exact_occurrence_and_last_token(self):
        pairs = torch.tensor([[[0, 0], [2, 2]]])
        x = windows([("Ada met Ada.", "Who?")], pairs)
        self.assertEqual(x[0].tolist(), list(encode("Who?", "Ada met Ada.", "Ada")))
        self.assertEqual(x[1, 1].nonzero().flatten().tolist(), [34])
        text = "a " * 511 + "end"
        last = windows([(text, "Which?")], torch.tensor([[[511, 511]]]))
        self.assertEqual(last[0, 0, 56], index("end"))
        self.assertEqual(last[0, 1].nonzero().flatten().tolist(), [56])
        self.assertEqual(last[0, 0, 57:].sum(), 0)

    def test_alignment_and_missing_inputs(self):
        bridge = LanguageWorkspace()
        with self.assertRaises(ValueError):
            bridge(None, torch.zeros(1, 2, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            windows([], torch.zeros(1, 2, 2, dtype=torch.long))

    def test_grammar_affects_ranking_verification_and_recurrent_state(self):
        bridge = LanguageWorkspace().eval()
        workspace = Deliberation(64).eval()
        args = (torch.randn(1, 2, 266), torch.ones(1, 2, dtype=torch.bool),
                torch.randn(1, 96), torch.randn(1, 128), torch.randn(1, 64))
        texts = [("Ada met Tom.", "Who met Tom?")]
        pairs = torch.tensor([[[0, 0], [2, 2]]])
        parent = workspace(*args)[-1]
        before = workspace(*args, language=bridge(texts, pairs))[-1]
        for old, new in zip(parent, before, strict=True):
            torch.testing.assert_close(old, new)
        optimizer = torch.optim.SGD(bridge.project.parameters(), lr=.01)
        sum(x.sum() for x in before).backward()
        optimizer.step()
        bridge.zero_grad()
        after = workspace(*args, language=bridge(texts, pairs))[-1]
        for old, new in zip(parent, after, strict=True):
            self.assertFalse(torch.equal(old, new))
        after[1].sum().backward()
        self.assertGreater(bridge.grammar.step.weight_hh.grad.norm().item(), 0)
