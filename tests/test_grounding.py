import unittest

import numpy as np
import torch

from data_pipeline.grounding import describe, detail_text
from model_core.grounding import calibrated_similarity, competitors, symmetric
from model_core.studio import StudioPCA
from scripts.grounding_audit import rerank


class GroundingTests(unittest.TestCase):
    def test_gallery_centering(self):
        x = torch.randn(6, 8)
        y = torch.randn(7, 8)
        scores = calibrated_similarity(x, y)
        torch.testing.assert_close(scores, (x - x.mean(0)) @ (y - y.mean(0)).T)
        pair = torch.cat([x.mean(0, keepdim=True), x[:1]])
        torch.testing.assert_close(2 * calibrated_similarity(pair, y)[1], scores[0])

    def test_measurements_and_caption_boundary(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[:32] = 220
        record = describe(image, dict(id="a", caption="星" * 160, prose="background"))
        self.assertIn("brighter at the top", record["visual"])
        self.assertIn("220 and 0", record["evidence"])
        self.assertLessEqual(len(detail_text(record).encode()), 224)

    def test_domain_and_duplicate_exclusion(self):
        captions = torch.tensor([[1, 5], [1, 6], [1, 6], [1, 8]])
        groups = torch.tensor([1, 1, 1, 2])
        logits = torch.eye(4)
        valid, hard = competitors(captions, groups, logits)
        self.assertFalse(valid[1, 2])
        self.assertFalse(valid[3].any())
        self.assertEqual(hard[1], 0)
        self.assertEqual(symmetric(logits, torch.zeros_like(valid)).item(), 0)

    def test_paired_loss_and_inference(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        torch.manual_seed(6)
        model = StudioPCA(32, 2)
        image = torch.rand(4, 3, 64, 64)
        text = torch.randint(4, 260, (4, 12))
        detail = torch.randint(4, 260, (4, 226))
        extra = torch.tensor([0, 0, 1, 1])
        loss, metrics, _ = model(image, text, text, text, torch.arange(4), detail, extra)
        self.assertTrue(torch.isfinite(loss))
        for name in ("semantic", "detailed", "describe"):
            grad, = torch.autograd.grad(metrics[name], model.image_encoder.weight, retain_graph=True)
            self.assertGreater(grad.norm(), 0)
        loss.backward()
        self.assertGreater(model.project[1].weight.grad.norm(), 0)
        scores = rerank(model.eval(), model.encode(image=image), text)
        torch.testing.assert_close(scores.mean(0), torch.zeros(4), atol=1e-5, rtol=0)
