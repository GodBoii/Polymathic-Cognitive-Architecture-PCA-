import unittest

import torch

from model_core.hierarchical_planner import Task
from model_core.self_practice import Replay, attempt
from scripts.delivery_world import DeliveryWorld, DOORS
from scripts.rebuild_policy import fresh_cases, rebuild
from scripts.self_practice import discover, signature, split


class PracticeTests(unittest.TestCase):
    def test_discovery_without_demonstrations(self):
        training, _ = split()
        skills = discover(training["ring"], 42)
        self.assertEqual(set(skills), {("walk", "pick", "walk", "drop"),
                                       ("pick", "walk", "drop"), ("walk", "drop"), ("drop",)})

    def test_layout_exclusions(self):
        training, tests = split()
        seen = {signature(t) for tasks in training.values() for t in tasks}
        for suite in (tests, fresh_cases()):
            for cases in suite.values():
                self.assertEqual(len(cases), 64)
                for task in cases.values():
                    self.assertNotIn(signature(task), seen)
                    seen.add(signature(task))

    def test_memory_bound_and_repeatability(self):
        a, b = Replay(8, 42), Replay(8, 42)
        a.add(range(100))
        for i in range(100):
            b.add([i])
        self.assertEqual(a.records, b.records)
        self.assertEqual(len(set(a.records)), 8)
        self.assertEqual(a.seen, 100)
        self.assertTrue(any(i >= 8 for i in a.records))
        with self.assertRaises(ValueError):
            Replay(-1, 0)

    def test_failed_retries_consume_budget(self):
        task = Task(("sam", "coin"), 0, (2, 2), ((1, 1),), DOORS, ("plain", "plain"), 3)
        skills = {("pick", "walk", "drop"): 1}
        for jam, expected in ((None, True), ("door/0-1/loaded", False)):
            world = DeliveryWorld(task, 1, "certain", jam)
            solved, records, trace = attempt(task, world, skills, None, heuristic=True)
            self.assertEqual(len(trace), 3)
            self.assertEqual(solved, expected)
            self.assertEqual(records[0][1], 4/3 if expected else 0.)

    def test_offline_learning_preserves_source(self):
        records = [([float(i)]*18, float(i)) for i in (0, 1)]*16
        original = list(records)
        with torch.random.fork_rng():
            model = rebuild(records, 42, False)
            rebuild(records, 42, True)
            scores = model(torch.tensor([records[i][0] for i in (0, 1)]))
        self.assertGreater(float(scores[1].detach()-scores[0].detach()), .8)
        self.assertEqual(records, original)
