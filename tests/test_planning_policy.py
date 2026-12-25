import unittest
from dataclasses import replace

import torch

from model_core.hierarchical_planner import Action, Experience, Task, satisfied
from model_core.learned_planner import inspect_source, inspection_target, predict_options
from model_core.planning_policy import PlanningPolicy, abstract, ground, mine_skills, proposals, route
from scripts.check_layout_transfer import signature
from scripts.delivery_world import DOORS, DeliveryWorld
from scripts.planning_dataset import demonstration, make_task
from scripts.transition_data import simulate


class PrimitiveOracle:
    def rollout(self, p, h, actions):
        results = []
        for state, hidden, steps in zip(p.tolist(), h.tolist(), actions.tolist()):
            for event in steps:
                state, hidden = simulate(state, hidden, event)
            results.append(state)
        return torch.tensor(results), h


class LearnedPlanning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.task = Task(("sam", "ball", "case"), 0, (3, 2, 3),
                         ((1, 2),), DOORS, ("plain",)*3, 10)

    def test_demonstrations_are_executable(self):
        for i in range(10):
            task = make_task(1000+i)
            env = DeliveryWorld(task, 1, "certain")
            state = task.initial
            for segment in demonstration(task):
                for action in segment:
                    state, worked = env(state, action)
                    self.assertTrue(worked)
            self.assertEqual(len(satisfied(task, state)), 3)

    def test_abstract_and_rebind(self):
        path = [Action("walk", i) for i in (1, 2)]
        pattern = abstract([Action("pick", 1), *path, Action("drop", 1)])
        self.assertEqual(pattern, ("pick", "walk", "drop"))
        grounded = ground(pattern, self.task, self.task.initial, 2, 2)
        self.assertEqual(grounded, (Action("pick", 2), *path, Action("drop", 2)))
        self.assertIsNone(ground(pattern, self.task, self.task.initial, 2, 0))

    def test_suffix_recovers_arrival(self):
        library = mine_skills([demonstration(self.task)], minimum=1)
        self.assertIn(("drop",), library)
        choices, _ = proposals(self.task, (5, 0, 3), 1, library, Experience())
        self.assertEqual(choices, [(1, 2, (Action("drop", 1),))])

    def test_grounding_never_reads_unseen_target(self):
        library = {("pick", "walk", "drop"): 2}
        masked = (3, 2, 7)
        self.assertEqual(proposals(self.task, masked, 10, library, Experience()), ([], []))

    def test_batched_prediction_masks_short_routes(self):
        choices, x = proposals(self.task, self.task.initial, 10,
                               {("pick", "walk", "drop"): 1}, Experience())
        states = predict_options(PrimitiveOracle(), self.task, self.task.initial, choices)
        for (cargo, room, _), state in zip(choices, states):
            self.assertEqual(state[cargo], 3+room)
        scores, values = PlanningPolicy()(torch.tensor(x))
        self.assertEqual(scores.shape, values.shape)
        self.assertEqual(scores.numel(), len(choices))

    def test_negative_observation_eliminates_room(self):
        task = replace(self.task, initial=(3, 2, 7))
        visits = []
        def sensor(room):
            visits.append(room)
            return room == 1
        p, left, _ = inspect_source(task, DeliveryWorld(task, 3, "certain"),
                                    {1:.1, 3:.9}, sensor)
        self.assertEqual(visits, [3, 1])
        self.assertEqual(left, 7)
        self.assertEqual(p[2], 4)
        self.assertEqual(task.initial[2], 7)

    def test_failed_inspection_does_not_invent_location(self):
        task = replace(self.task, initial=(3, 2, 7), budget=1)
        p, left, _ = inspect_source(task, DeliveryWorld(task, 1, "certain"), {2:1.}, lambda _: True)
        self.assertIsNone(p)
        self.assertEqual(left, 0)
        self.assertEqual(inspection_target(DOORS, 0, {1:.1, 2:.9}), 1)
        with self.assertRaises(ValueError):
            route(((0, 1),), 0, 2)

    def test_signature_ignores_entity_order_and_material_only_when_requested(self):
        other = Task(("case", "sam", "ball"), 1, (3, 3, 0), ((2, 2),), DOORS,
                     ("metal", "plain", "plain"), 10)
        self.assertEqual(signature(self.task), signature(other))
        self.assertNotEqual(signature(self.task, True), signature(other, True))
        self.assertNotEqual(signature(self.task), signature(replace(other, goals=((2, 1),))))


if __name__ == "__main__":
    unittest.main()
