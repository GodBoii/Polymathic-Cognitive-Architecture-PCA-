import unittest

import torch

from model_core.expansion import GRAMMAR, UNIFIED, counts, expand
from model_core.multitask import MultitaskPCA
from model_core.semantic_loop import Meaning


class ExpansionTests(unittest.TestCase):
    @torch.no_grad()
    def test_unified_budget_and_initial_outputs(self):
        model = MultitaskPCA(384, 8, 6998, 208).eval()
        self.assertEqual(sum(counts(model).values()), 33_992_870)
        reference = {}
        for path, width, *_ in UNIFIED:
            x = torch.randn(2, width)
            inputs = (x, x) if path == "workspace.refine" else (x,)
            reference[path] = inputs, model.get_submodule(path)(*inputs)
        expand(model, UNIFIED)
        expected = dict.fromkeys(
            "reader recall calendar workspace energy matcher image sense visual_feedback "
            "task topics next_action year_feedback".split(), 5_000_000)
        expected.update(core=50_000_000, pilot=1_000_000, document=3329)
        self.assertEqual(counts(model), expected)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 116_003_329)
        for path, (inputs, original) in reference.items():
            torch.testing.assert_close(model.get_submodule(path)(*inputs), original, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            expand(model, UNIFIED)

    def test_grammar_initialization_and_update(self):
        model = Meaning(grammar=True)
        x = torch.randn(3, 128)
        expected = model.seed(x).detach()
        expand(model, GRAMMAR)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_000_000)
        torch.testing.assert_close(model.seed(x), expected)
        model.seed(x).square().mean().backward()
        self.assertGreater(model.seed.delta[-1].weight.grad.abs().sum().item(), 0)
