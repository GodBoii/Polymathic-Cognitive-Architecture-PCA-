"""Infer recurring reliability patterns from the outcomes of primitive actions."""
from model_core.hierarchical_planner import Experience


class RuleMemory:
    """Two latent contexts per action family, with one assignment per mission."""

    def __init__(self, hazard=.04):
        if not 0 < hazard < .5:
            raise ValueError("Switch probability must be between zero and one half")
        self.hazard = hazard
        self.profiles = (Experience(), Experience())
        self.beliefs = {}
        self.pending = {}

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
        for family, p in self.beliefs.items():
            self.beliefs[family] = self.hazard + (1-2*self.hazard)*p
