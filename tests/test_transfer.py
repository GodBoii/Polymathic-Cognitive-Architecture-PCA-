import unittest

from model_core.transfer import OPS, Transfer, combine, compatible, encode
from train.transfer import exercises


class TransferTests(unittest.TestCase):
    def test_program_does_not_see_real_subjects(self):
        x, y = exercises(8, 500)
        self.assertTrue(all(q.count("entity") == 2 for q in x))
        self.assertEqual(set(y), set(range(len(OPS))))
        self.assertEqual(encode(x[:3], "cpu").shape, (3, 2048))

    def test_membership_contains_no_answer_and_reloads(self):
        m = Transfer()
        m.register([("number", "Boron", "5"), ("planet", "Test 3 b", "1992")])
        self.assertEqual(m.bind("Boron or Test 3 b?"), ("entity or entity?", ["Boron", "Test 3 b"]))
        self.assertTrue(m.supports("boron", "number"))
        self.assertFalse(m.supports("boron", "symbol"))
        self.assertFalse(m.supports("1992", "planet"))
        other = Transfer()
        other.register([("symbol", "Neon", "Ne")])
        m.load_state_dict(other.state_dict())
        self.assertFalse(m.supports("boron", "number"))
        self.assertTrue(m.supports("neon", "symbol"))

    def test_evidence_reversal_and_uncertainty(self):
        subjects = ["left", "right"]
        facts = [("8", .99), ("12", .95)]
        self.assertEqual(combine("higher", subjects, facts, None), "right")
        self.assertEqual(combine("higher", subjects, facts[::-1], None), "left")
        self.assertEqual(combine("gap", subjects, facts, None), "4")
        self.assertEqual(combine("sum", subjects, facts, None), "20")
        self.assertEqual(combine("lower_symbol", subjects, facts, str.upper), "LEFT")
        self.assertEqual(combine("earlier", subjects, facts, None), "Unknown")
        for value in [("7", .8), ("Unknown", 1.), ("128", 1.), ("-1", 1.)]:
            self.assertEqual(combine("higher", subjects, [value, facts[1]], None), "Unknown")
        self.assertEqual(combine("later", subjects, [("1900", 1.)]*2, None), "Equal")

    def test_incompatible_questions_are_rejected(self):
        self.assertFalse(compatible("higher", "which entity has greater mass than entity?"))
        self.assertFalse(compatible("lower", "greater atomic number entity vs entity"))
        self.assertFalse(compatible("higher", "symbol of the higher atomic number"))
        self.assertFalse(compatible("earlier", "which book was written earlier?"))
        self.assertTrue(compatible("higher_symbol", "symbol of the higher atomic number"))
        self.assertTrue(compatible("years", "how many years apart were they published?"))

    def test_unrelated_and_missing_inputs(self):
        m = Transfer()
        m.register([("number", "Cerium", "58"), ("number", "Polonium", "84")])
        self.assertIsNone(m.resolve(None, "Write a story about cerium and polonium"))
        self.assertEqual(m.resolve(None, "Which of cerium and polonium melts at a lower temperature?"), "Unknown")
        self.assertEqual(m.resolve(None, "Which has a greater atomic number, cerium or Zyxium?"), "Unknown")
