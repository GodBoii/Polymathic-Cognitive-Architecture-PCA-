import unittest

import torch

from model_core.dynamic_world import Timeline, Retrieval, normalize_names, question
from model_core.event_reader import Event, split_events
from model_core.addressed_workspace import AddressedWorkspace
from model_core.language_workspace import CAPACITY, ROOMS


class DynamicWorldTests(unittest.TestCase):
    def setUp(self):
        # Orthogonal keys and a known readout make tests independent of saved training runs.
        model = AddressedWorkspace(1, CAPACITY, 4)
        with torch.no_grad():
            model.address.weight.copy_(torch.eye(24, 48)*10)
            model.render.weight.copy_(torch.eye(24, 48)[20:])
            model.render.bias.zero_()
        self.world = Timeline(Retrieval(model), {"john": "he", "mary": "she"})

    def room(self, text):
        return self.world.query(question(text))["room"]

    def test_detachment_does_not_follow_old_parent(self):
        self.world.apply(Event("place", item="ball", target="box"))
        self.world.apply(Event("carry", "john", "box", "kitchen"))
        self.world.apply(Event("remove", "he", "ball", "box"))
        self.world.apply(Event("carry", "they", "it", "garden"))
        self.world.apply(Event("move", "mary", "box", "office", empty=True))
        self.assertEqual(self.room("Where is the ball?"), "garden")
        self.assertEqual(self.room("Where was the ball previously?"), "kitchen")
        self.assertEqual(self.room("Where is box?"), "office")
        self.assertIsNone(self.room("Where was ball before event 2?"))
        self.assertEqual(self.room("Where was ball after event 2?"), "kitchen")
        self.assertEqual(self.room("Where was ball initially?"), "kitchen")
        self.assertEqual(self.world.states[3]["ball"], "kitchen")
        self.assertEqual(self.world.states[1], {"ball": "box"})

    def test_hidden_item_tracks_container_and_recovery(self):
        for event in (Event("place", item="key", target="pouch"),
                      Event("place", item="pouch", target="box"),
                      Event("hide", "mary", "key"),
                      Event("carry", "she", "box", "garden")):
            self.world.apply(event)
        result = self.world.query(question("Where is key?"))
        self.assertTrue(result["hidden"])
        self.assertEqual(result["room"], "garden")
        self.assertEqual(result["reads"], 4)
        self.world.apply(Event("lose", "mary", "box"))
        self.assertIsNone(self.room("Where is key?"))
        self.world.apply(Event("move", "mary", "box", "office"))
        self.assertEqual(self.room("Where is key?"), "office")
        self.assertEqual(self.room("Where was key previously?"), "garden")

    def test_transfer_and_drop(self):
        self.world.apply(Event("carry", "john", "bag", "hall"))
        self.world.apply(Event("give", "he", "it", "mary"))
        self.assertIsNone(self.room("Where is bag?"))
        self.world.apply(Event("walk", "she", target="office"))
        self.world.apply(Event("drop", "she", "it"))
        self.world.apply(Event("walk", "mary", target="garden"))
        self.assertEqual(self.room("Where is it?"), "office")
        self.assertEqual(self.room("Where is he?"), "hall")

    def test_invalid_actions_are_atomic(self):
        self.world.apply(Event("place", item="key", target="bag"))
        original = self.world.trace()
        for bad in (Event("move", "mary", "bag", "key"),
                    Event("remove", "mary", "key", "basket"),
                    Event("move", "mary", "bag", "hall", True),
                    Event("place", item="key", target="garden"),
                    Event("drop", "mary", "bag")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.world.apply(bad)
            self.assertEqual(self.world.trace(), original)
            self.assertEqual(self.world.people, [])

    def test_ambiguity_and_bad_index(self):
        with self.assertRaises(ValueError):
            self.room("Where is it?")
        for actor in ("jim", "bob"):
            self.world.apply(Event("walk", actor, target="hall"))
        with self.assertRaises(ValueError):
            self.world.apply(Event("walk", "he", target="garden"))
        with self.assertRaises(ValueError):
            self.room("Where was bob after event 3?")

    def test_alias_and_inflection_normalization(self):
        story, questions, aliases = normalize_names(
            "The blue bag is called kit. Kit is carried by Jo from hall to office.",
            ["Where is kit?"])
        self.assertEqual(aliases, {"kit": "blue_bag"})
        self.assertEqual(questions, ["where is blue_bag?"])
        self.assertEqual(split_events(story), [(["jo", "carried", "blue_bag", "to", "office"], "", "hall")])
        self.assertEqual(split_events("They enter office and pick up key.")[1][0],
                         ["they", "picks", "up", "key"])
        with self.assertRaises(ValueError):
            normalize_names("Case is called box. Bag is called box.", [])

    def test_unknown_endpoint_stays_unknown(self):
        self.world.apply(Event("place", item="book", target="case"))
        self.world.apply(Event("move", "lee", "pen", "hall"))
        self.assertIsNone(self.room("Where is book?"))
        self.assertIsNone(self.room("Where is cat?"))
        self.assertEqual(self.room("Where is pen?"), ROOMS[1])


if __name__ == "__main__":
    unittest.main()
