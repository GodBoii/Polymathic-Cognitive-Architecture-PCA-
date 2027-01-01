import unittest
from types import SimpleNamespace

import torch

from model_core.grounded_decoder import copy_mix, distribution, answer_logits, yes_no
from train.focused import object_crops, traversal
from data_pipeline.unified_pairs import decode


class FocusTests(unittest.TestCase):
    def test_boolean_format_and_abstention(self):
        class Tokenizer:
            def encode(self, text, add_bos=False, add_eos=False):
                if add_bos:
                    self.prompt = text
                    return [1, 4]
                return [5 if text == "yes" else 6, 2]

        class Decoder:
            token = 5

            def question_memory(self, x):
                return x

            def piece_logits(self, x, memory):
                scores = torch.zeros(1, x.size(1), 8)
                scores[:, -1, self.token if x.size(1) == 2 else 2] = 1
                return scores

        session = SimpleNamespace(sp=Tokenizer(), device="cpu", model=SimpleNamespace(core=Decoder()))
        for token, expected in ((5, "yes"), (6, "no"), (7, "Unknown")):
            session.model.core.token = token
            self.assertEqual(yes_no(session, "Is it red?", " It  is red. "), expected)
            self.assertEqual(session.sp.prompt, "Context: It is red.\nQuestion: Is it red?\nAnswer:")
        with self.assertRaises(ValueError):
            yes_no(session, "Is it red?", "")

    def test_image_training_crop_and_caption(self):
        image = torch.zeros(2, 3, 64, 64)
        image[:, :, 20:44, 20:44] = 1
        boxes = torch.tensor([[[1., .5, .5, .25, .25]], [[2., .5, .5, .25, .25]]])
        crops, captions = object_crops(image, boxes)
        self.assertEqual(crops.shape, image.shape)
        self.assertGreater(float(crops.mean()), .95)
        self.assertEqual(decode(captions[0]), "a person")
        self.assertEqual(decode(captions[1]), "a bicycle")

    def test_resumable_no_replacement(self):
        for size in (1, 12, 6007):
            indices = traversal(size, size, 0, 79)
            self.assertEqual(sorted(indices), list(range(size)))
            self.assertEqual(indices[1:], traversal(size, size-1, 1, 79))

    def test_verified_copy_is_causal_and_normalized(self):
        logits = torch.zeros(1, 3, 10, requires_grad=True)
        spans = torch.tensor([[[5, 6, 2], [7, 6, 2], [8, 9, 2]]])
        rank = torch.tensor([[2., 1., 9.]], requires_grad=True)
        check = torch.ones_like(rank, requires_grad=True)
        weights = distribution([(rank, check, torch.ones(1))], torch.tensor([[True, True, False]]))
        probs = copy_mix(logits, spans, weights, torch.tensor([[5, 6]]))
        torch.testing.assert_close(probs.sum(-1), torch.ones(1, 3))
        self.assertEqual(probs.argmax(2).tolist(), [[5, 6, 2]])
        other = copy_mix(logits, spans, weights, torch.tensor([[4, 6]]))
        torch.testing.assert_close(probs[:, 0], other[:, 0])
        torch.testing.assert_close(other[:, 1:], logits[:, 1:].softmax(2))
        (-probs[0, 1, 6].log()).backward()
        for p in (logits, rank, check):
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_padded_prompts_and_empty_prefix(self):
        class Core:
            def question_memory(self, x):
                return x
            def piece_logits(self, x, memory):
                return x.unsqueeze(-1)
        prompt = torch.tensor([[1, 8, 3], [1, 5, 6]])
        prefix = torch.tensor([[9, 2], [7, 2]])
        result = answer_logits(Core(), prompt, prefix)
        self.assertEqual(result.squeeze(-1).tolist(), [[8, 9, 2], [6, 7, 2]])
        torch.testing.assert_close(answer_logits(Core(), prompt, prefix[:, :0]), result[:, :1])
