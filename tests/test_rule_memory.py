import json
from pathlib import Path
import tempfile
import unittest

from model_core.rule_memory import RuleMemory
from scripts.delivery_world import reliability
from scripts.rule_summary import read_trials, summarize


class RuleMemoryTests(unittest.TestCase):
    def test_partial_reversals(self):
        for key in ("grip/cloth", "grip/metal", "grip/plain", "door/1-2/empty",
                    "door/1-2/loaded", "door/0-3/loaded", "release"):
            grip, door = ("reversed", "normal") if key.startswith("grip") else ("normal", "reversed")
            self.assertEqual(reliability(key, "grips_only"), reliability(key, grip))
            self.assertEqual(reliability(key, "doors_only"), reliability(key, door))
        with self.assertRaises(ValueError):
            reliability("grip/cloth", "missing")

    def test_recurring_context_recalls_unobserved_opposite_grip(self):
        memory = RuleMemory()
        for cloth in (True, False):
            for _ in range(12):
                for _ in range(3):
                    memory.observe("grip/cloth", cloth)
                    memory.observe("grip/metal", not cloth)
                memory.finish_mission()
        self.assertGreater(memory.rate("grip/metal"), .8)
        for _ in range(3):
            memory.observe("grip/cloth", True)
        self.assertLess(memory.rate("grip/metal"), .25)

    def test_door_surprise_does_not_move_grip_belief(self):
        memory = RuleMemory()
        for _ in range(8):
            memory.observe("door/0-1/loaded", True)
            memory.observe("grip/metal", False)
            memory.finish_mission()
        before = memory.rate("grip/metal")
        door = memory.rate("door/0-1/loaded")
        for _ in range(6):
            memory.observe("door/0-1/loaded", False)
        self.assertEqual(memory.rate("grip/metal"), before)
        self.assertLess(memory.rate("door/0-1/loaded"), door)
        self.assertEqual(memory.rate("release"), 1.)

    def test_save_resume_and_corrupt_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rules.json"
            memory = RuleMemory()
            memory.observe("grip/metal", False)
            with self.assertRaises(ValueError):
                memory.save(path)
            memory.finish_mission()
            memory.save(path)
            restored = RuleMemory.load(path)
            for m in (memory, restored):
                m.observe("grip/cloth", True)
                m.finish_mission()
            self.assertEqual(restored.episodes, 2)
            self.assertEqual(restored.profiles, memory.profiles)
            self.assertEqual(restored.beliefs, memory.beliefs)
            data = json.loads(path.read_text())
            data["profiles"][0]["grip/metal"] = [-1, 0]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                RuleMemory.load(path)

    def test_logged_controls_and_pairing(self):
        path = Path(__file__).resolve().parents[1]/"research/changing_rules.jsonl"
        streams = read_trials(path)
        for schedule in ("stable", "joint", "reverse", "partial", "uneven"):
            summary = summarize(streams, [schedule], "informed")
            self.assertEqual(summary["all"], 0.)
            self.assertEqual(summary["trials"], 360)
            for seed in (42, 43, 44):
                self.assertEqual(streams[schedule, "online", seed][0],
                                 streams[schedule, "contexts", seed][0])
