import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data_pipeline.objects import describe, objects
from data_pipeline.omni_batches import map_images
from model_core.omni import Omni, assign
from scripts.omni_eval import detection_counts, overlap
from scripts.omni_samples import speech_signal


class OmniTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(41)

    def test_scene_coordinates_and_caption(self):
        row = dict(width=200, height=100, objects=dict(
            bbox=[[150, 5, 200, 25], [0, 0, 100, 100]], category=[2, 0]))
        slots = objects(row)
        self.assertEqual(slots.shape, (4, 5))
        np.testing.assert_allclose(slots[0], [1, .25, .5, .5, 1.])
        self.assertIn("person", describe(slots))
        self.assertIn("left of", describe(slots))
        row["objects"]["bbox"][0] = [70, 0, 30, 10]
        with self.assertRaises(ValueError):
            objects(row)

    def test_file_backed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scene.npz"
            x = np.random.default_rng(12).integers(0, 256, (2, 128, 128, 3), dtype=np.uint8)
            np.savez(p, rgb=x, ids=np.arange(2))
            mapped = map_images(p, 2)
            np.testing.assert_array_equal(mapped[1], x[1])
            self.assertFalse(mapped.flags.writeable)
            del mapped
            with self.assertRaises(ValueError):
                map_images(p, 3)
            np.savez_compressed(p, rgb=x)
            with self.assertRaises(ValueError):
                map_images(p, 2)

    def test_permutation_and_duplicate_detections(self):
        logits = torch.full((1, 4, 81), -4.)
        logits[0, [0, 1, 2, 3], [2, 1, 1, 0]] = 4.
        boxes = torch.tensor([[[.2, .2, .2, .2], [.7, .7, .1, .1],
                               [.7, .7, .1, .1], [.1, .2, .3, .4]]])
        truth = torch.zeros(1, 4, 5)
        truth[0, 0, 0], truth[0, 1, 0] = 1, 2
        truth[0, :2, 1:] = boxes[0, [1, 0]]
        assigned = assign(logits, boxes, truth)
        self.assertEqual(assigned[0, 0, 0], 2)
        self.assertEqual(detection_counts(logits, boxes, truth),
                         dict(located=2, predicted=3, annotated=2))
        torch.testing.assert_close(overlap(boxes, boxes).diagonal(dim1=1, dim2=2), torch.ones(1, 4))

    def test_causal_tokens_and_motion(self):
        model = Omni(64, 2).eval()
        x = torch.randint(4, 4096, (2, 9))
        changed = x.clone()
        changed[:, 5:] = 7
        torch.testing.assert_close(model.piece_logits(x)[:, :5], model.piece_logits(changed)[:, :5])
        clip = torch.rand(2, 4, 3, 64, 64)
        self.assertFalse(torch.allclose(model.video_state(clip), model.video_state(clip.flip(1))))
        with self.assertRaises(ValueError):
            model.video_state(clip[:, :1])

    def test_all_paths_receive_gradients(self):
        model = Omni(64, 2)
        text = torch.randint(4, 260, (2, 12))
        target = torch.zeros(2, 4, 5)
        target[:, 0] = torch.tensor([1., .4, .5, .6, .7])
        labels = torch.tensor([0, 3])
        data = dict(scene=(torch.rand(2, 3, 128, 128), target, text),
                    video=(torch.rand(2, 4, 3, 64, 64), labels, text),
                    speech=(torch.rand(2, 6144), labels, text), language=text)
        for kind, batch in data.items():
            terms = model.task(kind, batch)
            self.assertTrue(torch.isfinite(sum(terms.values())))
            sum(terms.values()).backward()
        for weight in [model.objects.classes.weight, model.objects.box[-1].weight,
                       model.objects.seeds, model.speech[0].weight, model.sound[-1].weight,
                       model.motion[0].weight, model.video_head.weight, model.pieces.weight,
                       model.up[0].weight, model.source_to_latent.out_proj.weight]:
            self.assertGreater(weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is None for p in model.objects.backbone.parameters()))
        self.assertFalse(model.objects.backbone.training)
        generated = speech_signal(model.eval(), ["seven"], iterations=2)
        self.assertEqual(generated.shape, (1, 6144))
        self.assertTrue(torch.isfinite(generated).all())
