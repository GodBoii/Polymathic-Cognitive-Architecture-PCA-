import random
import unittest

import torch

from data_pipeline.grid_words import spans
from data_pipeline.adaptive import Expanded
from data_pipeline.instruction_pairs import example
from data_pipeline.unified_pairs import tokens
from model_core.adaptive import AdaptiveOmni, giou
from train.adaptive import BASE, block, probabilities


class AdaptiveTests(unittest.TestCase):
    def test_geometry(self):
        truth = torch.tensor([[.2, .2, .1, .1]])
        other = truth.clone()
        other[:, :2] = .8
        torch.testing.assert_close(giou(truth, truth), torch.ones(1))
        self.assertLess(giou(truth, other).item(), 0)

    def test_training_schedule(self):
        init = dict(av=1., instruction=5., scene=3.)
        changed = dict(av=.4, instruction=6., scene=3.)
        weights = probabilities(changed, init, init)
        self.assertAlmostEqual(sum(weights.values()), 1.)
        self.assertGreater(weights["instruction"], weights["av"])
        self.assertEqual(set(block(random.Random(7), weights)), set(BASE))

    def test_phone_boundaries(self):
        rows = [dict(phone=s, duration=.1, offset=i*.1)
                for i, s in enumerate(["SIL_S", "b_B", "ih_I", "n_E", "SIL", "g_B", "n_E"])]
        parts = spans(rows)
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(parts[0][0], .1)
        self.assertAlmostEqual(parts[1][1], .7)

    def test_prompt_lengths(self):
        class Fake:
            def encode(self, text, add_bos=False, add_eos=False):
                return [1]*add_bos + list(text.encode()) + [2]*add_eos
        row = dict(instruction="Explain water.", context="Context.", response="Answer.")
        ids, start, _ = example(Fake(), row)
        self.assertEqual(ids[start:start+8].tolist(), [*b"Answer.", 2])
        self.assertIsNone(example(Fake(), row, 10))

    def test_answer_mask_boundary_and_padding(self):
        data = Expanded.__new__(Expanded)
        data.instructions = torch.tensor([[1, 5, 6, 8, 9, 2, 3], [1, 7, 8, 2, 3, 3, 3]])
        data.starts = torch.tensor([3, 2])
        x, targets = data.extra("instruction", [0, 1], "cpu")
        self.assertEqual(x.shape, (2, 6))
        self.assertEqual(targets.tolist(), [[-100,-100,8,9,2], [-100,8,2,-100,-100]])

    def test_counterexample_uses_same_recording(self):
        data = Expanded.__new__(Expanded)
        data.av_labels = torch.tensor([1, 4, 3, 5])
        data.av_wave = torch.zeros(4, 6144)
        data.av_clips = torch.arange(4)[:, None, None, None, None].expand(4, 4, 64, 64, 3)
        _, correct, labels, _, wrong = data.extra("av", [1, 3, 2], "cpu")
        self.assertEqual(labels.tolist(), [4, 5, 3])
        torch.testing.assert_close(correct[:, 0, 0, 0, 0], torch.tensor([1., 3., 2.])/127.5-1)
        torch.testing.assert_close(wrong[:, 0, 0, 0, 0], torch.tensor([0., 2., 3.])/127.5-1)

    def test_new_gradients_and_output_shapes(self):
        before = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, before)
        torch.manual_seed(17)
        m = AdaptiveOmni(64, 2)
        image = torch.rand(2, 3, 128, 128)
        frames = torch.rand(2, 4, 3, 64, 64)
        text = torch.stack([tokens("set"), tokens("lay")])
        labels = torch.tensor([3, 1])
        y = torch.zeros(2, 4, 5)
        y[:, 0] = torch.tensor([2, .2, .3, .4, .2])
        torch.testing.assert_close(m.objects(image)[2], m.scene(image)[2])
        for task, batch in [
                ("scene", (image, y, text)),
                ("av", (torch.randn(2, 6144), frames, labels, text, frames.flip(0))),
                ("video", (frames, labels, text)), ("instruction", (text, text[:, 1:]))]:
            loss = sum(m.task(task, batch).values())
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for p in [m.regions.key.weight, m.regions.delta[-1].weight, m.generator.output.weight,
                  m.synchrony[-1].weight, m.word[-1].weight, m.modality, m.pieces.weight]:
            self.assertGreater(p.grad.norm(), 0)
        self.assertEqual(m.synthesize(text, steps=2).shape, image.shape)
        self.assertEqual(m.synthesize(text, video=True, steps=2).shape, frames.shape)
        with self.assertRaises(ValueError):
            m.combine((None, None, None))
