import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline.auto_lessons import acquire, bucket, exercises, normalize
from train.auto_evaluation import gate, weakness
from train.autonomous import Coach, current, replay_skills, write_json


def scores(loss=3., accuracy=.1):
    return {"facts": dict(loss=loss, accuracy=accuracy, n=32),
            "reading": dict(loss=2., accuracy=.6, n=24)}


class LearningTests(unittest.TestCase):
    def test_replay_uses_only_diagnostic_regressions(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            report = dict(accepted=False, before=[scores(), scores()],
                          after=[scores(4.), scores(2.)])
            report["after"][1]["reading"]["accuracy"] = 0.
            write_json(folder/"cycle-000000.json", report)
            self.assertEqual(replay_skills(folder, 1, scores(), "image"), ["facts"])
            self.assertEqual(replay_skills(folder, 1, scores(), "facts"), [])
            report["accepted"] = True
            write_json(folder/"cycle-000001.json", report)
            self.assertEqual(replay_skills(folder, 2, scores(), "image"), [])

    def test_selection_rotates_and_gates(self):
        self.assertEqual(weakness(scores(), []), "facts")
        self.assertEqual(weakness(scores(), ["facts"]*4), "reading")
        self.assertTrue(gate(scores(), scores(2.8), "facts")[0])
        for result in [scores(), scores(2., 0), scores(math.nan)]:
            self.assertFalse(gate(scores(), result, "facts")[0])
        regression = scores(2.)
        regression["reading"]["accuracy"] = .3
        self.assertFalse(gate(scores(), regression, "facts")[0])

    def test_exercise_splits_and_labels(self):
        for kind in ("arithmetic", "instructions"):
            sets = [set(exercises(kind, i, 419, 64)) for i in range(3)]
            self.assertEqual(len(set.union(*sets)), 192)
        self.assertEqual(bucket("Mary  went home."), bucket("mary went HOME"))
        self.assertIsNone(normalize("time", dict(premise="A", hypothesis="B", label=4)))
        self.assertIsNone(normalize("science", dict(choices=dict(label=["A","B"], text=["red","Red"]),
                                                  answerKey="B", humanScore=1., fact1="A", question_stem="B")))

    def test_tampered_cache_never_used(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"time.parquet"
            path.write_bytes(b"bad data")
            with self.assertRaises(ValueError):
                acquire(Path(d), "time")

    def test_failed_confirmation_restores_parent_and_records_attempts(self):
        with TemporaryDirectory() as d:
            coach = Coach.__new__(Coach)
            coach.folder = Path(d)
            coach.control = dict(slot="A", step=20, cycle=0, recent=[], attempts=0, accepted=0)
            coach.start, coach.cycle, coach.target = 20, 0, "facts"
            coach.before = [scores(), scores()]
            coach.model = coach.tasks = coach.lessons = coach.dev = coach.state = coach.rng = None
            class Optimizer:
                param_groups = []
                def zero_grad(self, **kwargs):
                    pass
            coach.opt = Optimizer()
            coach.rates = []
            coach.scale = .35
            with patch("train.autonomous.evaluate", side_effect=[scores(2.), scores(4.)]), \
                    patch("train.foundation.resume", return_value=(20, set(), {})) as restore:
                self.assertEqual(coach.finish(25, set(), {}), 20)
                restore.assert_called_once()
            self.assertEqual(current(coach.folder)["slot"], "A")
            self.assertEqual(current(coach.folder)["attempts"], 5)
            with patch("train.autonomous.evaluate", side_effect=[scores(2.), scores(2.)]), \
                    patch("train.autonomous.persist", side_effect=OSError("interrupted save")):
                with self.assertRaises(OSError):
                    coach.finish(25, set(), {})
            self.assertEqual(current(coach.folder)["slot"], "A")
            with patch("train.autonomous.evaluate", side_effect=[scores(2.), scores(2.)]), \
                    patch("train.autonomous.persist"):
                self.assertEqual(coach.finish(25, set(), {}), 25)
            self.assertEqual(current(coach.folder)["slot"], "B")
