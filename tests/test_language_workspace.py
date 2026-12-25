import unittest

import torch

from model_core.language_workspace import (
    CAPACITY, CHILD, PARENT, QUERY, ROOMS, ReaderRenderer, clauses_from_text, features, parse,
)


class LanguageTests(unittest.TestCase):
    def test_inverse_order_and_interleaved_question(self):
        words = clauses_from_text("Crate holds key. Where is key? Crate is in office.")
        parsed = parse(words, [[PARENT, 0, CHILD], [0, 0, QUERY], [CHILD, 0, 0, PARENT]])
        self.assertEqual(parsed.facts, {"key": "crate", "crate": "office"})
        self.assertEqual(parsed.ids[0], 0)
        self.assertEqual(parsed.ids[1:3], [1, CAPACITY + ROOMS.index("office")])

    def test_reject_invalid_graphs(self):
        for first, second in (("key", "missing"), ("box", "key"), ("crate", "garden")):
            words = [["key", "box"], [first, second], ["key"]]
            with self.subTest(first=first), self.assertRaises(ValueError):
                parse(words, [[CHILD, PARENT], [CHILD, PARENT], [QUERY]])
        with self.assertRaises(ValueError):
            parse([["key", "hall"], ["key", "office"], ["key"]],
                  [[CHILD, PARENT], [CHILD, PARENT], [QUERY]])

    def test_identity_is_external_to_roles(self):
        self.assertEqual(features(["key", "holds", "ball"]), features(["x9", "holds", "hall"]))
        model = ReaderRenderer()
        with torch.no_grad():
            model.roles.weight.zero_()
            model.roles.bias.zero_()
            model.roles.bias[QUERY] = 5
        ids = torch.tensor([features(["where", "is", "ball"])])
        self.assertEqual(model.predict_roles(ids)[0, :3].tolist(), [0, 0, QUERY])
        self.assertEqual(model.predict_roles(ids, False)[0, :3].tolist(), [QUERY]*3)

    def test_invalid_text(self):
        for text in ("Where is key?", "Key is in hall. Where is key!", "a " * 20 + ". Where is a?"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                clauses_from_text(text)

    def test_unknown_word_must_be_assigned(self):
        with self.assertRaises(ValueError):
            parse([["ball", "not", "hall"], ["ball"]], [[CHILD, 0, PARENT], [QUERY]])


if __name__ == "__main__":
    unittest.main()
