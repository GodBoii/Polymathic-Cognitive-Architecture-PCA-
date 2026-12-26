"""Infer recurring reliability patterns from the outcomes of primitive actions."""
import json
from pathlib import Path
import tempfile

from model_core.hierarchical_planner import Experience


class RuleMemory:
    """Two latent contexts per action family, with one assignment per mission."""

    def __init__(self, hazard=.04):
        if type(hazard) not in (float, int) or not 0 < hazard < .5:
            raise ValueError("Switch probability must be between zero and one half")
        self.hazard = hazard
        self.profiles = (Experience(), Experience())
        self.beliefs = {}
        self.pending = {}
        self.episodes = 0

    @staticmethod
    def family(key):
        if key.startswith("grip/"):
            return "grip"
        if key.startswith("door/") and key.endswith("/loaded"):
            return "loaded"
        return None

    def rate(self, key):
        family = self.family(key)
        a, b = self.profiles
        if family is None:
            return a.rate(key)
        p = self.beliefs.get(family, 0.)
        return (1-p)*a.rate(key) + p*b.rate(key)

    def observe(self, key, worked):
        family = self.family(key)
        a, b = self.profiles
        if family is None:
            a.observe(key, worked)
            return
        p = self.beliefs.get(family, 0.)
        u, v = a.rate(key), b.rate(key)
        first = (1-p)*(u if worked else 1-u)
        second = p*(v if worked else 1-v)
        self.beliefs[family] = second/(first+second)
        self.pending.setdefault(family, []).append((key, worked))

    def finish_mission(self):
        """Assign evidence after seeing the entire mission, then predict the next context."""
        for family, events in self.pending.items():
            profile = self.profiles[int(self.beliefs[family] > .5)]
            for key, worked in events:
                profile.observe(key, worked)
        self.pending.clear()
        self.episodes += 1
        for family, p in self.beliefs.items():
            self.beliefs[family] = min(1-self.hazard, self.hazard + (1-2*self.hazard)*p)

    def save(self, path):
        if self.pending:
            raise ValueError("Finish the mission before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(version=1, hazard=self.hazard, episodes=self.episodes,
                    beliefs=self.beliefs, profiles=[p.counts for p in self.profiles])
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            staging.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (not isinstance(data, dict) or set(data) != {"version", "hazard", "episodes",
                                                       "beliefs", "profiles"}
                or data["version"] != 1 or type(data["episodes"]) is not int
                or data["episodes"] < 0 or not isinstance(data["profiles"], list)
                or len(data["profiles"]) != 2 or not isinstance(data["beliefs"], dict)):
            raise ValueError("Invalid rule memory")
        memory = cls(data["hazard"])
        memory.episodes = data["episodes"]
        for family, p in data["beliefs"].items():
            if (family not in ("grip", "loaded") or type(p) not in (int, float)
                    or not memory.hazard <= p <= 1-memory.hazard):
                raise ValueError("Invalid context probability")
            memory.beliefs[family] = p
        for profile, counts in zip(memory.profiles, data["profiles"]):
            if not isinstance(counts, dict):
                raise ValueError("Invalid context counts")
            for pair in counts.values():
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(type(n) is not int or not 0 <= n <= 2**53 for n in pair)):
                    raise ValueError("Invalid context counts")
            profile.counts = counts
        return memory
