"""Planner regressions independent of locally trained checkpoints."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from model_core.hierarchical_planner import Action, Experience, Search, Task, execute, satisfied
from scripts.delivery_world import DeliveryWorld, DOORS
from scripts.transition_data import simulate


class ExactModel:
    def step(self, states, flags, actions):
        predictions = [simulate(p, h, a) for p, h, a in zip(
            states.tolist(), flags.tolist(), actions.tolist())]
        return tuple(torch.tensor(column) for column in zip(*predictions))


def bundle():
    return Task(("sam", "book", "key", "case"), 0, (4, 3, 3, 4),
                ((1, 2), (2, 2)), DOORS, ("plain",)*4, 5)


def trial(task, memory=None, jam=None, reuse=False, repair=True):
    planner = Search(task, ExactModel(), memory or Experience())
    return execute(planner, DeliveryWorld(task, 1, "certain", jam), repair=repair, reuse=reuse)


class PlanningTests(unittest.TestCase):
    def test_generates_container_delivery(self):
        task = bundle()
        result = trial(task)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 4)
        self.assertEqual(result["trace"][0]["arg"], 3)
        self.assertEqual(task.initial, (4, 3, 3, 4))
        self.assertFalse(satisfied(task, (6, 3, 3, 0)))

    def test_two_uncertain_steps_and_retry_value(self):
        # One pickup, one walk, one release. Both uncertain steps must work.
        task = replace(bundle(), goals=((1, 1),), doors=((0, 1),))
        planner = Search(task, ExactModel(), Experience())
        _, value, _ = planner.decide(task.initial, 3)
        self.assertAlmostEqual(value, .75**2 - .002*(1+.75+.75**2))
        _, retry_value, _ = planner.decide(task.initial, 4)
        # One spare action can absorb either a failed pickup or a failed crossing.
        success = .75**2*(1+2*.25)
        expected_steps = 1 + 1 + (.75**2 + 2*.75*.25) + 2*.75**2*.25
        self.assertAlmostEqual(retry_value, success - .002*expected_steps)

    def test_route_repair_and_stop(self):
        task = bundle()
        blocked = "door/0-1/loaded"
        self.assertEqual(trial(task, jam=blocked, repair=False)["reason"], "stopped_after_failure")
        repaired = trial(task, jam=blocked)
        self.assertTrue(repaired["success"])
        self.assertEqual(repaired["switched"], 1)
        self.assertEqual([s["arg"] for s in repaired["trace"] if s["action"] == "walk"], [1, 3, 2])

    def test_unavailable_and_unreachable(self):
        self.assertEqual(trial(replace(bundle(), initial=(4, 3, 3, 8)))["reason"], "unknown_location")
        self.assertEqual(trial(replace(bundle(), doors=((0, 1),)))["reason"], "no_viable_subplan")
        too_short = trial(replace(bundle(), budget=2))
        self.assertFalse(too_short["success"])
        self.assertEqual(too_short["steps"], 0)

    def test_release_irrelevant_cargo(self):
        task = replace(bundle(), initial=(4, 4, 0, 4), goals=((1, 2),))
        result = trial(task)
        self.assertTrue(result["success"])
        self.assertEqual(result["trace"][0]["action"], "drop")

    def test_saved_reuse_and_map_change(self):
        task = bundle()
        memory = Experience()
        for _ in range(3):
            self.assertTrue(trial(task, memory)["success"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"experience.json"
            memory.save(path)
            restored = Experience.load(path)
            self.assertEqual(memory, restored)
            result = trial(task, restored, reuse=True)
            self.assertEqual(result["reused"], 1)
            self.assertEqual(result["expanded"], 0)
            changed = replace(task, doors=((0, 3), (3, 2)))
            fallback = trial(changed, restored, reuse=True)
            self.assertEqual(fallback["reused"], 0)
            self.assertTrue(fallback["success"])
            path.write_text(json.dumps(dict(version=1, counts={"x": [-1, 0]}, strategies={}, episodes=2)))
            with self.assertRaises(ValueError):
                Experience.load(path)

    def test_discount_and_failed_mission(self):
        memory = Experience()
        trial(bundle(), memory, jam="grip/plain")
        self.assertEqual(memory.strategies, {})
        rate = memory.rate("grip/plain")
        self.assertLess(rate, .75)
        memory.discount(.5)
        self.assertGreater(memory.rate("grip/plain"), rate)
        with self.assertRaises(ValueError):
            memory.discount(0)

    def test_bad_task_and_goal_split(self):
        with self.assertRaises(ValueError):
            replace(bundle(), initial=(4, 2, 1, 4))
        with self.assertRaises(ValueError):
            replace(bundle(), goals=((1, 2), (1, 3)))
        split = replace(bundle(), goals=((1, 2), (2, 3)), budget=10)
        self.assertTrue(trial(split)["success"])


if __name__ == "__main__":
    unittest.main()
