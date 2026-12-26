"""Learn delivery scores from observed progress without a demonstration policy."""

import random

import torch
from torch import nn

from model_core.hierarchical_planner import Experience, context_key, satisfied
from model_core.planning_policy import proposals


class ProgressModel(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(18, 48), nn.SiLU(), nn.Linear(48, 32),
                         nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        return super().forward(features).squeeze(-1)


class Replay:
    """Uniform reservoir over past attempts, independent of exploration randomness."""
    def __init__(self, capacity, seed):
        if capacity < 0:
            raise ValueError("Negative replay capacity")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.seen = 0
        self.records = []

    def add(self, records):
        for record in records:
            self.seen += 1
            if len(self.records) < self.capacity:
                self.records.append(record)
            elif self.capacity:
                index = self.rng.randrange(self.seen)
                if index < self.capacity:
                    self.records[index] = record

    def update(self, model, optimizer, recent, steps=12):
        if not recent:
            return
        pool = self.records + recent
        x = torch.tensor([r[0] for r in pool], dtype=torch.float32)
        y = torch.tensor([r[1] for r in pool], dtype=torch.float32)
        for _ in range(steps):
            old = 32 if self.records else 0
            indices = torch.randint(len(recent), (64-old,)) + len(self.records)
            if old:
                indices = torch.cat((indices, torch.randint(len(self.records), (old,))))
            loss = nn.functional.mse_loss(model(x[indices]), y[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.add(recent)


@torch.no_grad()
def attempt(task, world, skills, model, *, rng=None, visits=None, epsilon=0., heuristic=False,
            memory=None):
    """Commit to a grounded option, counting failed retries against its realized return."""
    state, left = task.initial, task.budget
    memory = Experience() if memory is None else memory
    records, trace = [], []
    done = len(satisfied(task, state))
    while left and done < len(task.goals):
        choices, x = proposals(task, state, left, skills, memory)
        if not choices:
            break
        if epsilon and rng.random() < epsilon:
            if visits is None:
                index = rng.randrange(len(choices))
            else:
                # Sample least visited relational contexts, independent of entity IDs.
                keys = [(f[0], f[1], f[2], f[3], f[12]) for f in x]
                counts = [visits.get(key, 0) for key in keys]
                low = min(counts)
                index = rng.choice([i for i, n in enumerate(counts) if n == low])
                key = keys[index]
                visits[key] = low + 1
        elif heuristic:
            index = max(range(len(x)), key=lambda i: (x[i][1]-x[i][2])/x[i][16])
        else:
            index = int(model(torch.tensor(x, dtype=torch.float32)).argmax())
        before = left
        for action in choices[index][2]:
            while left:
                key = context_key(task, state, action)
                state, worked = world(state, action)
                memory.observe(key, worked)
                trace.append((action.verb, action.arg, worked))
                left -= 1
                if worked:
                    break
            if not left:
                break
        now = len(satisfied(task, state))
        records.append((x[index], 4.*(now-done)/(before-left)))
        done = now
    return done == len(task.goals), records, trace
