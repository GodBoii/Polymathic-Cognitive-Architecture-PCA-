import unittest
from types import SimpleNamespace

import torch

from model_core.grounded_decoder import evidence_prompt
from train.direct_answers import answer_cost, conditioned_loss


class DirectTests(unittest.TestCase):
    def test_marker_keeps_original_checkpoint_prompts(self):
        prompt = torch.tensor([[1, 5, 6], [1, 7, 3]])
        sp = SimpleNamespace(encode=lambda text: [8, 9])
        model = SimpleNamespace()
        self.assertIs(evidence_prompt(model, sp, prompt), prompt)
        model.separate_evidence = True
        expected = [[1, 8, 9, 5, 6], [1, 8, 9, 7, 3]]
        self.assertEqual(evidence_prompt(model, sp, prompt).tolist(), expected)

    def test_first_content_skips_whitespace(self):
        logits = torch.zeros(1, 4, 10, requires_grad=True)
        labels = torch.tensor([[-100, 4, 7, 2]])
        answer_cost(logits, labels, 4).sum().backward()
        self.assertEqual(float(logits.grad[0, 0].abs().sum()), 0.)
        self.assertGreater(abs(logits.grad[0, 2, 7]), abs(logits.grad[0, 1, 4]))

    def test_same_answer_is_not_a_negative_and_prompt_excludes_answer(self):
        class Stub:
            def question_memory(self, prompt):
                self.prompt = prompt
                return prompt.float()

            def piece_logits(self, prefix, memory):
                return torch.zeros(*prefix.shape, 10)
        core = Stub()
        ids = torch.tensor([[1, 5, 7, 2, 3], [1, 8, 9, 7, 2]])
        labels = torch.tensor([[-100, 7, 2, -100], [-100, -100, 7, 2]])
        loss = conditioned_loss(core, ids, labels, 4)
        self.assertEqual(core.prompt.tolist(), [[1, 5, 3], [1, 8, 9]])
        torch.testing.assert_close(loss, 1.4*torch.tensor(10.).log())
