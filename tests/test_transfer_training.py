import random
import re
import unittest
import torch

from data_pipeline.knowledge import split
from data_pipeline.transfer_training import key
from train.focused import boolean_pairs, masked_batch, varied_instruction


class SupplementalTests(unittest.TestCase):
    def test_counterfactual_pairs(self):
        rows = boolean_pairs(random.Random(89), ["June", "Jo", "Mae"])
        self.assertEqual(len(rows), 8)
        for yes, no in zip(rows[::2], rows[1::2]):
            self.assertEqual(yes[0], no[0])
            self.assertNotEqual(yes[1], no[1])
            self.assertEqual((yes[2], no[2]), ("yes", "no"))

    def test_only_answers_and_end_tokens_receive_labels(self):
        ids = torch.tensor([[1, 15, 12, 2, 3, 3], [1, 6, 15, 9, 2, 3]])
        x, labels = masked_batch(ids, torch.tensor([2, 3]), "cpu")
        self.assertEqual(x.shape, (2, 5))
        self.assertEqual(labels.tolist(), [[-100, 12, 2, -100], [-100, -100, 9, 2]])

    def test_equivalent_prompts_stay_together(self):
        variants = ["Who built it?", " WHO built    it ", "Who built it!"]
        self.assertEqual(len({key(q) for q in variants}), 1)
        self.assertEqual(len({split(key(q)) for q in variants}), 1)

    def test_varied_practice_targets(self):
        rng = random.Random(875)
        seen = set()
        for _ in range(300):
            q, answer = varied_instruction(rng, ["orange"])
            question = q.removeprefix("Please respond briefly. ").removeprefix("Output only the answer. ")
            numbers = [int(n) for n in re.findall(r"\d+", question)]
            if question.startswith(("Add ", "Find ", "Start ")):
                expected = str(sum(numbers))
            elif question.startswith("Pick "):
                expected = str(max(numbers))
            elif question.startswith("Which "):
                expected = str(min(numbers))
            elif question.startswith("Is "):
                expected = "yes" if numbers[0] < numbers[1] else "no"
            else:
                self.assertIn("orange", question)
                expected = "orange"
            seen.add(question.split()[0])
            self.assertEqual(answer, expected)
        self.assertEqual(len(seen), 9)
