import copy
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from model_core.causal_discovery import Designs, Discovery, review_switch
from model_core.consequences import Consequences
from scripts.discover_rules import (DESIGN, OUTPUTS, SETTINGS, TEST, TRAIN, effects, stream)
from scripts.discovery_summary import read_results, summarize
from scripts.intervention_world import completion, deliver, transitions, truth


class DiscoveryTests(unittest.TestCase):
    def test_sparse_interaction_and_recall(self):
        agent = Discovery(Designs(("x", "y", "tag"), list(product((0, 1), repeat=3))), ("z",))
        for flip, event in ((0, "new"), (1, "new"), (0, "recall")):
            for _ in range(8):
                for i, (x, y, _) in enumerate(product((0, 1), repeat=3)):
                    agent.observe(i, [x ^ y ^ flip])
            report = agent.consolidate()["z"]
            self.assertEqual(report["event"], event)
            self.assertEqual(report["parents"], ["x", "y"])
            self.assertEqual(report["slot"], flip)

    def test_hidden_boundary(self):
        agent = Discovery(Designs(("x",), [[0], [1]]), ("z",))
        start = copy.deepcopy(agent)
        trials = [(0, [i//16]) for i in range(32)]
        for index, bits in trials:
            agent.observe(index, bits)
        winner, cut = review_switch(start, agent, trials)
        self.assertEqual(cut, 16)
        winner.consolidate()
        self.assertGreater(winner.predict_current()[0, 0], .9)
        self.assertEqual(start.samples, 0)
        self.assertEqual(agent.samples, 32)

    def test_controls_and_validation(self):
        agent = Discovery(DESIGN, OUTPUTS)
        rng = np.random.default_rng(5)
        self.assertEqual(len(DESIGN.parents), 22)
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertEqual(len(TEST)+len(TRAIN), len(SETTINGS))
        self.assertIn(agent.choose([3, 9], rng), (3, 9))
        for ids in ([], [-1], [64]):
            with self.assertRaises(ValueError):
                agent.choose(ids, rng)
        for bits in ([0, 1], [0, -1, 1]):
            with self.assertRaises(ValueError):
                agent.observe(0, bits)
        with self.assertRaises(ValueError):
            agent.consolidate()

    def test_learned_transitions_match_reference(self):
        model = Consequences(3, 4)
        rates = truth((2, 1, 0))
        self.assertTrue((model.values(rates, 5, 3)[:, 0] == 0).all())
        for bits in product((0, 1), repeat=3):
            model.observe(bits, transitions(bits))
        for turns in (2, 3, 5, 8):
            np.testing.assert_allclose(model.values(rates, turns, 3)[:, 0], completion(rates, turns))

    def test_spill_requires_new_pickup(self):
        draws = [[0, 0, .99], [0, 0, 0]] + [[0, 0, .99]]*3
        success, trace = deliver(SETTINGS[0], (0, 0, 0), draws)
        self.assertTrue(success)
        self.assertEqual(trace, ["pickup", "spill", "pickup", "cross", "release"])
        self.assertFalse(deliver(SETTINGS[0], (0, 0, 0), draws[:-1])[0])

    def test_control_contrasts(self):
        rates = np.array(SETTINGS)[TEST][:, [4, 5, 0]]
        boost, brace = effects(rates)
        self.assertTrue((boost == [1, 0, 0]).all())
        self.assertTrue((brace == [0, 1, 0]).all())

    def test_no_future_schedule_input(self):
        a = next(stream(42, "joint", "active"))
        b = next(stream(42, "stable", "active"))
        a.pop("schedule")
        b.pop("schedule")
        self.assertEqual(a, b)

    def test_published_experiment(self):
        path = Path(__file__).resolve().parents[1]/"research/discovery.jsonl"
        groups = read_results(path)
        for key, rows in groups.items():
            self.assertEqual(len(rows), 60)
            self.assertEqual(summarize(rows)["oracle"], summarize(groups[key[0], "active"])["oracle"])
