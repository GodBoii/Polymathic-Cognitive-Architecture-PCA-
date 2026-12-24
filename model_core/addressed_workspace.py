"""A structured PCA variant for inputs with known entity and relation IDs."""
import torch
from torch import nn


class AddressedWorkspace(nn.Module):
    """Repeatedly retrieve values using a continuous query.

    Input consists of a query ID followed by one destination per entity in
    address order. Terminal IDs persist under further reads. This structure
    is supplied by the caller, not inferred from natural language.
    """
    def __init__(self, steps, entities, terminals, width=48, identity=True):
        super().__init__()
        if min(entities, terminals, width) <= 0 or steps < 0:
            raise ValueError("Invalid workspace dimensions or depth")
        self.steps = steps
        self.entities = entities
        self.address = nn.Embedding(entities + terminals, width)
        self.read = nn.Linear(width, width, bias=False)
        if identity:
            nn.init.eye_(self.read.weight)
        self.render = nn.Linear(width, terminals)

    def _values(self, x):
        if x.ndim != 2 or x.size(1) != self.entities + 1:
            raise ValueError("Expected a query followed by one destination per entity")
        ends = self.address.weight[self.entities:].expand(len(x), -1, -1)
        return torch.cat((self.address(x[:, 1:]), ends), dim=1)

    def _update(self, state, values):
        scores = self.read(state) @ self.address.weight.T
        weights = (scores / state.size(-1)**.5).softmax(dim=-1)
        return torch.bmm(weights.unsqueeze(1), values).squeeze(1)

    def forward(self, x, swap=False):
        values = self._values(x)
        state = self.address(x[:, 0])
        for _ in range(self.steps):
            state = self._update(state, values)
        return self.render(state.roll(1, 0) if swap else state)

    @torch.no_grad()
    def adaptive(self, x, limit=8):
        """Stop updating rows when the nearest embedding is a terminal."""
        if limit < 1:
            raise ValueError("Positive read limit required")
        values = self._values(x)
        state = self.address(x[:, 0])
        active = torch.arange(len(x), device=x.device)
        counts = torch.zeros_like(x[:, 0])
        keys = nn.functional.normalize(self.address.weight)
        for _ in range(limit):
            state[active] = self._update(state[active], values[active])
            counts[active] += 1
            nearest = (state[active] @ keys.T).argmax(-1)
            active = active[nearest < self.entities]
            if not len(active):
                break
        return self.render(state), counts
