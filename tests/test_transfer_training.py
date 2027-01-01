import random
import re
import unittest

from data_pipeline.knowledge import split
from data_pipeline.transfer_training import key
from train.focused import varied_instruction


class SupplementalTests(unittest.TestCase):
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
