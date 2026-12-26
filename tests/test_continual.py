import unittest

import torch

from data_pipeline.knowledge import split
from data_pipeline.spatial import SCENES, spatial_batch, voxels
from model_core.continual import Continual, construction_loss, overlap
from train.continual import schedule


class ContinualTests(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, before)

    def test_partitions_and_time_schedule(self):
        self.assertEqual(split("Example Article"), split("example article"))
        self.assertEqual(len(SCENES), len(set(SCENES)))
        losses = dict(multilingual=2., reading=1., spatial=.5)
        meta = dict(initial=losses, best=losses)
        early = schedule(0, losses, meta)
        late = schedule(.65, losses, meta)
        self.assertAlmostEqual(sum(late.values()), 1.)
        self.assertGreater(early["articles"], late["articles"])
        self.assertLess(early["multilingual"], late["multilingual"])
        self.assertGreater(min(late.values()), 0)

    def test_volume_reward_and_policy_gradient(self):
        torch.manual_seed(7)
        _, scene, truth = spatial_batch(range(16), "cpu")
        torch.testing.assert_close(overlap(voxels(scene), truth), torch.ones(16))
        self.assertTrue((overlap(truth.flip(0), truth) < 1).all())
        logits = torch.zeros(16, 26, requires_grad=True)
        construction_loss(logits, scene, truth)["policy"].backward()
        self.assertGreater(logits.grad.norm(), 0)

    def test_variable_length_prompts_hide_answers(self):
        model = Continual(64, 2).eval()
        ids = torch.tensor([[1, 7, 8, 9, 2, 3], [1, 6, 7, 8, 9, 2]])
        targets = torch.tensor([[-100, 8, 9, 2, -100], [-100, -100, -100, 9, 2]])
        inputs = []
        model.pieces.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
        loss = model.task("reading", (ids, targets))["answer"]
        self.assertEqual(inputs[0].tolist(), [[1, 7, 3, 3], [1, 6, 7, 8]])
        loss.backward()
        self.assertGreater(model.prompt_gate.grad.abs(), 0)
        self.assertEqual(model.cfg.imagination_steps, 3)

    def test_3d_roundtrip_gradients(self):
        model = Continual(64, 2)
        batch = spatial_batch(range(4), "cpu")
        sum(model.task("spatial", batch).values()).backward()
        for layer in (model.volume, model.builder[-1]):
            self.assertGreater(layer.weight.grad.norm(), 0)
