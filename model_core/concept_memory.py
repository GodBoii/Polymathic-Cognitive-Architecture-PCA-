"""Persist the visual categories and selected partitions independently of a domain's rules."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from model_core.abstractions import Categories, fit_rules, partitions


@dataclass
class ConceptMemory:
    encoder: Categories
    groups: set

    @classmethod
    def learn(cls, tracks, actions, outcomes, seed):
        if tracks.ndim != 4 or tracks.shape[1] != 2:
            raise ValueError("Expected tracks for two objects")
        model = Categories.fit(tracks[:160].reshape(-1, *tracks.shape[2:]), seed)
        memory = cls(model, set())
        rates, memory.groups, rules = fit_rules(len(model.centers), memory.identities(tracks),
                                                actions, outcomes)
        return memory, rates, rules

    def identities(self, tracks):
        if tracks.ndim != 4 or tracks.shape[1] != 2:
            raise ValueError("Expected tracks for two objects")
        return self.encoder.infer(tracks.reshape(-1, *tracks.shape[2:])).argmax(1).reshape(-1, 2)

    def adapt(self, tracks, actions, outcomes):
        return fit_rules(len(self.encoder.centers), self.identities(tracks), actions,
                         outcomes, concepts=self.groups)

    def save(self, path):
        data = dict(version=1, centers=self.encoder.centers.tolist(),
                    variance=float(self.encoder.variance), groups=sorted(self.groups))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as out:
            json.dump(data, out, allow_nan=False)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (not isinstance(data, dict) or set(data) != {"version", "centers", "variance", "groups"}
                or data["version"] != 1 or type(data["variance"]) not in (float, int)
                or not isinstance(data["groups"], list)):
            raise ValueError("Malformed concept memory")
        model = Categories(data["centers"], data["variance"])
        possible = partitions(len(model.centers))
        groups = set()
        for item in data["groups"]:
            if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                    or item[0] not in (0, 1) or not isinstance(item[1], list)
                    or any(type(i) is not int for i in item[1]) or tuple(item[1]) not in possible):
                raise ValueError("Invalid category partition")
            groups.add((item[0], tuple(item[1])))
        return cls(model, groups)
