import random
import unittest

from data_pipeline.reasoning_pairs import record, render


class ReasoningPairsTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(question="What is formed?", choices=dict(label=["B","A"], text=["water","ice"]),
                        answerKey="A", fact1="Water freezes.", fact2="Freezing creates ice.",
                        combinedfact="Hidden conclusion", para="Shared paragraph.",
                        question_concept="Freezing")

    def test_shuffling_does_not_change_target_or_include_conclusion(self):
        item = record("qasc", self.row)
        rng = random.Random(49)
        prompts = set()
        for _ in range(20):
            prompt, context, answer = render(item, rng)
            self.assertEqual(answer, "ice")
            self.assertEqual(context, "Water freezes. Freezing creates ice.")
            prompts.add(prompt)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(render(item, rng, False)[0], self.row["question"])

    def test_grouping_and_duplicate_options(self):
        for source in ("commonsense", "qasc", "quartz"):
            one = record(source, self.row)
            two = record(source, dict(self.row, question="A rephrased prompt?"))
            self.assertEqual(one["group"], two["group"])
        self.row["choices"]["text"] = ["Water", "water!"]
        self.assertIsNone(record("commonsense", self.row))
