import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from model_core.abstractions import (Belief, Categories, design, fit_rules, pair_probabilities,
                                     partitions)
from model_core.causal_discovery import Mechanism, normalized
from model_core.concept_memory import ConceptMemory
from scripts.latent_world import HELD, TRAIN, testing as sample_cases, training
from scripts.representation_summary import read_results


class AbstractionTests(unittest.TestCase):
    def test_masks_and_frame_order(self):
        model = Categories([[-2., 0.], [2., 0.]], 1.)
        tracks = np.array([[[-1., np.nan], [np.nan, 0.]], [[np.nan]*2]*2])
        self.assertGreater(model.infer(tracks)[0, 0], .95)
        np.testing.assert_allclose(model.infer(tracks), model.infer(tracks[:, ::-1]))
        np.testing.assert_allclose(model.infer(tracks)[1], [.5, .5])
        np.testing.assert_allclose(pair_probabilities(model, tracks[None]).sum(), 1.)

    def test_invalid_observations(self):
        with self.assertRaises(ValueError):
            Categories.fit(np.full((8, 3, 2), np.nan), 42)
        with self.assertRaises(ValueError):
            Categories([[0]], 1.).infer([[[np.inf]]])
        with self.assertRaises(ValueError):
            design(4, 4)

    def test_partition_symmetry(self):
        groups = partitions(4)
        self.assertEqual(len(groups), 7)
        for group in groups:
            self.assertNotIn(tuple(sorted(set(range(4))-set(group))), groups)

    def test_batch_matches_sequential_evidence(self):
        rng = np.random.default_rng(34)
        pairs = rng.integers(2, size=(80, 2))
        actions = rng.integers(4, size=80)
        outcomes = rng.integers(2, size=(80, 3))
        fitted, _, _ = fit_rules(2, pairs, actions, outcomes)
        d, _ = design(2, 3)
        for j in range(3):
            model = Mechanism(d)
            for (a, b), act, bits in zip(pairs, actions, outcomes):
                model.observe((a*2+b)*4+act, bits[j])
            predicted = normalized(model.scores) @ model.predictions()[0]
            np.testing.assert_allclose(predicted, fitted[:, :, j].flatten())

    def test_three_way_interaction(self):
        pairs = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 80, axis=0)
        actions = np.tile(np.arange(4), 80)
        y = pairs[:, 0] ^ pairs[:, 1] ^ (actions//2)
        rates, _, rules = fit_rules(2, pairs, actions, np.repeat(y[:, None], 3, axis=1))
        self.assertEqual(len(rules[0]), 3)
        self.assertLess(rates[0, 0, 0], .1)
        self.assertGreater(rates[0, 2, 0], .9)

    def test_probe_selects_only_informative_action(self):
        rates = np.full((2, 4, 3), .5)
        rates[:, 2, 0] = [.1, .9]
        belief = Belief(rates, [.5, .5])
        self.assertEqual(belief.experiment(), 2)
        belief.observe(2, [1, 0, 0])
        np.testing.assert_allclose(belief.p, [.1, .9])
        self.assertEqual(belief.decide(np.eye(2, 4)), 1)
        with self.assertRaises(ValueError):
            belief.observe(2, [1, 2, 0])

    def test_memory_round_trip(self):
        memory, _, _ = ConceptMemory.learn(*training(42, False, 768), 42)
        target = training(42, True, 96)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"memory.json"
            memory.save(path)
            with self.assertRaises(FileExistsError):
                memory.save(path)
            restored = ConceptMemory.load(path)
            np.testing.assert_allclose(memory.adapt(*target)[0], restored.adapt(*target)[0])
            data = json.loads(path.read_text())
            data["groups"] = [[0, [99]]]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                ConceptMemory.load(path)

    def test_split_and_hidden_tracks(self):
        self.assertFalse(set(TRAIN) & set(HELD))
        x, ids, _, _ = sample_cases(42, True, 192)
        self.assertTrue(np.isnan(x[::2, 1]).all())
        self.assertEqual(set(ids), set(HELD))

    def test_published_ledger(self):
        path = Path(__file__).resolve().parents[1]/"research/representations.jsonl"
        rows = read_results(path)
        for (_, bench, mode), trials in rows.items():
            if bench != "independent":
                self.assertTrue(all(t[0] in HELD for t in trials))
            if mode == "informed":
                self.assertTrue(all(t[3] == 0 for t in trials))
