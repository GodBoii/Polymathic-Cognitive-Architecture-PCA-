import unittest

import torch

from model_core.learned_dynamics import LearnedDynamics, event_tensor, resolve_rooms
from scripts.transition_data import collect, room_of, simulate
from scripts.planning_tradeoffs import tasks


class TransitionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(2)

    def test_terminal_missing_and_cycles(self):
        links = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 8], [1, 0, 3, 5]])
        expected = torch.tensor([[4]*4, [8]*4, [8, 8, 5, 5]])
        torch.testing.assert_close(resolve_rooms(links), expected)

    def test_address_permutation_equivariance(self):
        parents, hidden, events, _, _ = collect(532, 32, 1, 6, stochastic=True)
        p, h, e = parents[:, 0], hidden[:, 0], events[:, 0]
        model = LearnedDynamics()
        original, flags = model(p, h, e)
        # Rename entities without changing any role or terminal.
        mapping = torch.tensor([4, 0, 1, 2, 5, 3, 6, 7, 8, 9, 10])
        order = mapping.argsort()[:6]
        renamed = e.clone()
        renamed[:, 1:4] = mapping[e[:, 1:4]]
        mass, invisible = model(mapping[p[:, order]], h[:, order], renamed)
        torch.testing.assert_close(mass[:, :, mapping], original[:, order])
        torch.testing.assert_close(invisible, flags[:, order])

    def test_alias_probabilities_sum_and_train(self):
        model = LearnedDynamics()
        p = torch.tensor([[2, 2]])
        action = torch.tensor([event_tensor("unobserved", 6, 6, 6)])
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        mass, _ = model(p, torch.zeros_like(p).bool(), action)
        self.assertAlmostEqual(float(mass[0, 0, 2].detach()), .4)
        self.assertAlmostEqual(float(mass[0, 0, 6].detach()), .6)
        (-mass[0, 0, 2].log()).backward()
        self.assertGreater(float(model.net[-1].bias.grad.norm()), 0)

    def test_forecast_matches_enumeration_without_mutation(self):
        p = torch.tensor([[3, 3, 1]])
        flags = torch.zeros_like(p).bool()
        actions = torch.tensor([[event_tensor("pick", 0, 1, 7, True), event_tensor("walk", 0, 7, 4)]])
        model = LearnedDynamics()
        result = model.forecast(p, flags, actions, torch.tensor([2]), 0)
        mass, hidden = model(p, flags, actions[:, 0])
        expected = torch.zeros(5)
        for i in range(8):
            after = mass.argmax(-1)
            after[0, 1] = i
            final, _ = model.step(after, hidden > 0, actions[:, 1])
            expected[int(resolve_rooms(final)[0, 2])-3] += mass[0, 1, i].detach()
        torch.testing.assert_close(result[0], expected)
        self.assertAlmostEqual(float(result.sum()), 1., places=6)
        self.assertEqual(p.tolist(), [[3, 3, 1]])
        self.assertFalse(flags.any())

    def test_empirical_pickup_and_non_pick_rejection(self):
        model = LearnedDynamics()
        p = torch.tensor([[2, 3], [2, 3]])
        flags = torch.zeros_like(p).bool()
        actions = torch.tensor([[event_tensor("pick", 0, 1, 6, risk)] for risk in (True, False)])
        # Force unaffected entities to keep their current parents.
        with torch.no_grad():
            model.net[-1].bias[0] = 30
        query = torch.tensor([1, 1])
        probs = model.forecast(p, flags, actions, query, 0, pickup_rate=.7)
        torch.testing.assert_close(probs[:, :2], torch.tensor([[.7, .3], [1., 0.]]))
        actions[:, 0, 0] = 0
        with self.assertRaises(ValueError):
            model.forecast(p, flags, actions, query, 0, pickup_rate=.7)

    def test_collection_and_independent_oracle(self):
        data = collect(531, 16, 24, 9)
        p, h, events, truth, target_h = data
        self.assertTrue(torch.equal(p[:, 1:], truth[:, :-1]))
        for i, j in [(0, 0), (15, 23), (7, 11)]:
            actual = simulate(p[i, j].tolist(), h[i, j].tolist(), events[i, j].tolist())
            self.assertEqual(actual, (truth[i, j].tolist(), target_h[i, j].tolist()))
            rooms = [room_of(actual[0], k) for k in range(9)]
            self.assertEqual(rooms, resolve_rooms(truth[i, j:j+1])[0].tolist())

    def test_price_changes_optimal_plan(self):
        for i, (_, plans, _, _, costs, rewards) in enumerate(tasks(24)):
            self.assertEqual(len({plan[0][2] for plan in plans}), 4)
            best = max(range(4), key=lambda j: rewards[j]-costs[j])
            self.assertEqual(bool(plans[best][0][4]), i % 4 >= 2)


if __name__ == "__main__":
    unittest.main()
