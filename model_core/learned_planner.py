"""Execute learned proposals, optionally investing in one more level of simulation."""
import torch

from functools import lru_cache

from model_core.hierarchical_planner import Action, Experience, context_key, location, satisfied
from model_core.learned_dynamics import event_tensor
from model_core.planning_policy import proposals, risks, route


def encode_step(task, action):
    n = len(task.names)
    item = n+4 if action.verb == "walk" else action.arg
    dest = n+action.arg if action.verb == "walk" else n+4
    return event_tensor(action.verb, task.actor, item, dest)


def predict_options(model, task, state, choices):
    batch = len(choices)
    lengths = [len(c[2]) for c in choices]
    n = len(state)
    pad = event_tensor("unobserved", n+4, n+4, n+4)
    steps = [[encode_step(task, a) for a in c[2]] + [pad]*(max(lengths)-len(c[2]))
             for c in choices]
    p = torch.tensor(state).expand(batch, -1)
    final, _ = model.rollout(p, torch.zeros_like(p).bool(), torch.tensor(steps))
    return [tuple(row) for row in final.tolist()]


def choose_features(logits, values, features, left):
    probs = logits.softmax(0)
    top = int(logits.argmax())
    margin = float(probs[top] - probs.topk(2).values[-1]) if len(probs)>1 else 1.
    return [margin, float(probs[top]), float(values[top]), left/14,
            features[top][15], features[top][16]/10, len(features)/32]


class PolicyRunner:
    def __init__(self, model, skills, dynamics, threshold):
        self.model, self.skills = model.eval(), skills
        self.dynamics = dynamics.eval()
        self.threshold = threshold

    @torch.no_grad()
    def decide(self, task, state, left, memory, mode):
        choices, features = proposals(task, state, left, self.skills, memory)
        if not choices:
            return None
        logits, raw = self.model(torch.tensor(features, dtype=torch.float32))
        values = raw.sigmoid()
        gate_x = choose_features(logits, values, features, left)
        score = float(self.model.gate(torch.tensor(gate_x)))
        extra = mode in ("lookahead", "no_value") or (mode == "adaptive" and score >= self.threshold)
        top = int(logits.argmax())
        explored = 0
        if mode == "value":
            top = int((logits.log_softmax(0)*.10 + values).argmax())
        if extra:
            ids = logits.topk(min(4, len(choices))).indices.tolist()
            candidates = [choices[i] for i in ids]
            futures = predict_options(self.dynamics, task, state, candidates)
            explored = len(ids)
            ranks = []
            for idx, future in zip(ids, futures):
                steps = choices[idx][2]
                done = len(satisfied(task, future))
                future_value = 0.
                if done == len(task.goals):
                    future_value = 1.
                elif mode != "no_value":
                    _, x = proposals(task, future, left-len(steps), self.skills, memory)
                    if x:
                        next_scores, next_values = self.model(torch.tensor(x, dtype=torch.float32))
                        future_value = float(next_values[next_scores.argmax()].sigmoid())
                # Estimated expected extra turns for independent retries.
                overhead = sum(1/p - 1 for p in risks(task, state, steps, memory))
                rank = future_value + .12*done - .08*overhead + .025*float(logits[idx]-logits.max())
                ranks.append(rank)
            top = ids[max(range(len(ids)), key=ranks.__getitem__)]
        obj, dest, steps = choices[top]
        return dict(cargo=obj, destination=dest, steps=steps, gate_x=gate_x,
                    gate_score=score, explored=explored, value=float(values[top]))

    def execute(self, task, environment, mode="adaptive", state=None, left=None, memory=None):
        if mode not in ("greedy", "value", "lookahead", "adaptive", "no_value", "primitive"):
            raise ValueError("Unknown planning mode")
        state = task.initial if state is None else state
        left = task.budget if left is None else left
        memory = Experience() if memory is None else memory
        trace, decisions = [], []
        active = mode
        while left and len(satisfied(task, state)) < len(task.goals):
            decision = self.decide(task, state, left, memory, active)
            if decision is None:
                break
            if active == "adaptive":
                # Gain targets compare whole mission policies, not individual decisions.
                active = "lookahead" if decision["gate_score"] >= self.threshold else "greedy"
            decisions.append(decision)
            segment = decision["steps"][:1] if mode == "primitive" else decision["steps"]
            for action in segment:
                key = context_key(task, state, action)
                state, worked = environment(state, action)
                trace.append((action, worked))
                memory.observe(key, worked)
                left -= 1
                if not worked:
                    break
        return dict(success=len(satisfied(task, state)) == len(task.goals), remaining=left,
                    steps=len(trace), explored=sum(d["explored"] for d in decisions),
                    decisions=decisions, trace=trace, final=state)


def inspection_target(doors, here, possible):
    """Minimize expected distance to first observation, including information en route."""
    @lru_cache(None)
    def solve(pos, unseen):
        if not unseen:
            return 0., None
        total = sum(possible[r] for r in unseen)
        choices = []
        for room in unseen:
            path = route(doors, pos, room)
            if any(r in unseen for r in path[:-1]):
                continue
            others = tuple(r for r in unseen if r != room)
            cost = len(path) + (1 - possible[room]/total)*solve(room, others)[0]
            choices.append((cost, room))
        return min(choices)
    return solve(here, tuple(sorted(possible)))[1]


def inspect_source(task, environment, possible, evidence, mode="belief", memory=None):
    """Start from the observed graph with one container location masked.

    The oracle exposes just a yes/no observation upon entering a room. The
    candidate rooms must include the actual one. No grasp is allowed until found.
    """
    state = task.initial
    hidden = [i for i, parent in enumerate(state) if parent == len(state)+4]
    if mode not in ("belief", "nearest", "ratio"):
        raise ValueError("Unknown inspection mode")
    if len(hidden) != 1 or not possible or any(not 0 <= r < 4 for r in possible):
        raise ValueError("Supply one unknown parent and candidate rooms")
    obj = hidden[0]
    remaining = dict(possible)
    if any(not 0 < p <= 1 for p in remaining.values()):
        raise ValueError("Invalid probability")
    left = task.budget
    memory = Experience() if memory is None else memory
    while remaining:
        here = location(state, task.actor)
        if here in remaining:
            if evidence(here):
                updated = list(state)
                updated[obj] = len(state)+here
                return tuple(updated), left, memory
            del remaining[here]
        if not remaining or left <= 0:
            break
        def rank(room):
            distance = len(route(task.doors, here, room))
            return (remaining[room] if mode == "ratio" else 1.) / distance
        target = (inspection_target(task.doors, here, remaining) if mode == "belief"
                  else max(sorted(remaining), key=rank))
        action = Action("walk", route(task.doors, here, target)[0])
        key = context_key(task, state, action)
        observed, worked = environment(state, action)
        memory.observe(key, worked)
        state = tuple(observed)
        left -= 1
    return None, left, memory
