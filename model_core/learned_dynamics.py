"""Shared neural transition for arbitrary numbers of entity addresses.

Inputs are parent pointers and events. No training simulator is called at inference.
The pointer head marginalizes duplicate candidate addresses before scoring.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.event_reader import ACTIONS

OPS = (*ACTIONS, "unobserved")
ROOM_COUNT = 4


def resolve_rooms(parents):
    """Follow direct links by pointer doubling. Open paths and cycles return unknown."""
    batch, size = parents.shape
    unknown = size + ROOM_COUNT
    terminals = torch.arange(size, unknown+1, device=parents.device).expand(batch, -1)
    links = torch.cat((parents, terminals), dim=1)
    for _ in range(size.bit_length()):
        links = links.gather(1, links)
    rooms = links[:, :size]
    return rooms.masked_fill(rooms < size, unknown)


def event_tensor(op, actor, item, target, risky=False):
    return [OPS.index(op), actor, item, target, int(risky)]


class LearnedDynamics(nn.Module):
    """Choose an address source per entity and predict whether it is hidden."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(OPS)+5, 64), nn.SiLU(),
                                 nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 6))

    def forward(self, parents, hidden, events):
        batch, size = parents.shape
        op, actor, item, target, risk = events.unbind(1)
        ids = torch.arange(size, device=parents.device)[None, :]
        roles = torch.stack((ids == actor[:, None], ids == item[:, None],
                             ids == target[:, None], hidden.bool(),
                             risk[:, None].expand_as(parents).bool()), -1)
        verb = F.one_hot(op, len(OPS))[:, None, :].expand(-1, size, -1)
        output = self.net(torch.cat((verb, roles), -1).float())
        # None of these choices depends on which event the model was given.
        candidates = torch.stack((parents, actor[:, None].expand_as(parents),
                                  target[:, None].expand_as(parents), resolve_rooms(parents),
                                  torch.full_like(parents, size+ROOM_COUNT)), -1)
        mass = output.new_zeros(batch, size, size+ROOM_COUNT+1)
        mass.scatter_add_(2, candidates, output[..., :5].softmax(-1))
        return mass, output[..., 5]

    @torch.no_grad()
    def step(self, parents, hidden, events):
        mass, visibility = self(parents, hidden, events)
        return mass.argmax(-1), visibility > 0

    @torch.no_grad()
    def rollout(self, parents, hidden, actions):
        for event in actions.unbind(1):
            parents, hidden = self.step(parents, hidden, event)
        return parents, hidden

    @torch.no_grad()
    def forecast(self, parents, hidden, actions, query, uncertain_index=None, pickup_rate=None):
        """Terminal room mass for candidate plans with at most one uncertain item write.

        Non-branching updates use modal predictions. At the branch, enumerate
        possible item destinations and propagate their learned probabilities.
        """
        batch, size = parents.shape
        if uncertain_index is None:
            final, _ = self.rollout(parents, hidden, actions)
            rooms = resolve_rooms(final).gather(1, query[:, None]).squeeze(1)
            return F.one_hot(rooms-size, ROOM_COUNT+1).float()
        if not 0 <= uncertain_index < actions.size(1):
            raise ValueError("Uncertain action outside plan")
        before, flags = self.rollout(parents, hidden, actions[:, :uncertain_index])
        event = actions[:, uncertain_index]
        item = event[:, 2]
        if (item >= size).any() or (item < 0).any():
            raise ValueError("A branch requires an affected entity")
        mass, unseen = self(before, flags, event)
        weights = mass[torch.arange(batch, device=parents.device), item]
        if pickup_rate is not None:
            if not 0 <= pickup_rate <= 1 or (event[:, 0] != OPS.index("pick")).any():
                raise ValueError("Expected a pickup branch and probability in [0,1]")
            # The calibrated version assumes exactly two outcomes, grip or stay.
            rate = torch.where(event[:, 4].bool(), pickup_rate, 1.).to(weights.dtype)
            weights = torch.zeros_like(weights)
            weights.scatter_add_(1, event[:, 1:2], rate[:, None])
            weights.scatter_add_(1, before.gather(1, item[:, None]), (1-rate)[:, None])
        rows, dest = weights.nonzero(as_tuple=True)
        after = mass.argmax(-1)[rows]
        after.scatter_(1, item[rows, None], dest[:, None])
        final, _ = self.rollout(after, (unseen > 0)[rows], actions[rows, uncertain_index+1:])
        rooms = resolve_rooms(final).gather(1, query[rows, None]).squeeze(1)
        result = mass.new_zeros(batch, ROOM_COUNT+1)
        result.index_put_((rows, rooms-size), weights[rows, dest], accumulate=True)
        return result


def load_dynamics(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["ops"] != OPS:
        raise ValueError("Event schema mismatch")
    model = LearnedDynamics()
    model.load_state_dict(data["state"])
    return model.eval()
