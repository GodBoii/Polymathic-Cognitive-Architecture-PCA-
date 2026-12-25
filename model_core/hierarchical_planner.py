"""Goal-directed delivery on a four-room map, with stochastic plan repair."""
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile

import torch

from model_core.learned_dynamics import event_tensor


@dataclass(frozen=True)
class Task:
    names: tuple
    actor: int
    initial: tuple
    goals: tuple
    doors: tuple
    grips: tuple
    budget: int

    def __post_init__(self):
        n = len(self.names)
        if not 2 <= n <= 20 or len(set(self.names)) != n or not 0 <= self.actor < n:
            raise ValueError("Use a unique name per entity and one actor")
        if len(self.initial) != n or len(self.grips) != n or not 1 <= self.budget <= 24:
            raise ValueError("Invalid state, grip labels or action budget")
        if not 1 <= len(self.goals) <= 3 or len(dict(self.goals)) != len(self.goals):
            raise ValueError("Supply one to three distinct delivery goals")
        if any(i == self.actor or not 0 <= i < n or not 0 <= r < 4 for i, r in self.goals):
            raise ValueError("Invalid object or destination")
        if any(a == b or min(a,b) < 0 or max(a,b) >= 4 for a,b in self.doors):
            raise ValueError("Invalid door")
        if not n <= self.initial[self.actor] < n+4 or self.initial.count(self.actor) > 1:
            raise ValueError("Locate the actor and allow at most one carried object")
        if any(not 0 <= v <= n+4 for v in self.initial):
            raise ValueError("Invalid parent")
        for obj in range(n):
            chain(self.initial, obj)


@dataclass(frozen=True, order=True)
class Action:
    verb: str
    arg: int


@dataclass(frozen=True)
class Option:
    goal: int
    cargo: int
    steps: tuple


def chain(state, obj):
    path = []
    while obj < len(state):
        if obj in path:
            raise ValueError("Containment cycle")
        path.append(obj)
        obj = state[obj]
    return tuple(path)


def location(state, obj):
    return state[chain(state, obj)[-1]] - len(state)


def held(task, state):
    return state.index(task.actor) if task.actor in state else None


def satisfied(task, state):
    # Delivery requires releasing the cargo. Walking through a room is insufficient.
    return frozenset(i for i, room in task.goals
                     if location(state, i) == room and task.actor not in chain(state, i))


@dataclass
class Experience:
    counts: dict = field(default_factory=dict)
    strategies: dict = field(default_factory=dict)
    episodes: int = 0

    def rate(self, key):
        if key == "release":
            return 1.
        wins, losses = self.counts.get(key, (0, 0))
        return (wins + 3) / (wins + losses + 4)

    def observe(self, key, worked):
        if key != "release":
            record = self.counts.setdefault(key, [0, 0])
            record[0 if worked else 1] += 1

    def discount(self, factor):
        """Downweight old trials at episode boundaries to track changing conditions."""
        if not 0 < factor <= 1:
            raise ValueError("Discount must be in (0, 1]")
        for record in self.counts.values():
            record[0] *= factor
            record[1] *= factor

    def finish(self, decisions, success):
        self.episodes += 1
        if success:
            for context, choice in decisions:
                self.strategies.setdefault(context, {})
                counter = self.strategies[context]
                counter[choice] = counter.get(choice, 0) + 1

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            name.write_text(json.dumps(dict(version=1, **vars(self)), indent=2), encoding="utf8")
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(data, dict) or data.pop("version", None) != 1:
            raise ValueError("Unsupported experience schema")
        if set(data) != {"counts", "strategies", "episodes"} or not isinstance(data["counts"], dict) or not isinstance(data["strategies"], dict):
            raise ValueError("Malformed experience")
        if type(data["episodes"]) is not int or data["episodes"] < 0:
            raise ValueError("Invalid episode count")
        for pair in data["counts"].values():
            if not isinstance(pair, list) or len(pair) != 2 or not all(
                type(n) in (int, float) and 0 <= n < float("inf") for n in pair
            ):
                raise ValueError("Invalid success or failure counts")
        for options in data["strategies"].values():
            if not isinstance(options, dict) or any(type(k) is not int or k < 0 for k in options.values()):
                raise ValueError("Invalid strategy records")
        return cls(**data)


def context_key(task, state, action):
    if action.verb == "pick":
        return "grip/" + task.grips[action.arg]
    if action.verb == "drop":
        return "release"
    a, b = sorted((location(state, task.actor), action.arg))
    return f"door/{a}-{b}/" + ("loaded" if held(task, state) is not None else "empty")


class Search:
    """Generate subplans and evaluate first-failure branches within the remaining horizon."""
    def __init__(self, task, model, memory, *, bundle=True, blind=False):
        self.task, self.model, self.memory = task, model, memory
        self.bundle, self.blind = bundle, blind
        self.paths = lru_cache(None)(self._paths)
        self.options = lru_cache(None)(self._options)
        self.transitions = lru_cache(None)(self._transitions)
        self.strategy = lru_cache(None)(self.strategy)
        self.network_calls = 0
        self.local_failures = Counter()

    def rate(self, key):
        if self.blind or key == "release":
            return 1.
        # Repeated recent failures can indicate a jam, even on a familiar route.
        return self.memory.rate(key) * .5**self.local_failures[key]

    def _paths(self, source, dest):
        paths = []
        def visit(node, path):
            if node == dest:
                paths.append(tuple(Action("walk", x) for x in path[1:]))
                return
            for a, b in self.task.doors:
                if node in (a, b):
                    nxt = a if node == b else b
                    if nxt not in path:
                        visit(nxt, path + [nxt])
        visit(source, [source])
        return tuple(sorted(set(paths), key=lambda p: (len(p), p)))

    def _options(self, state):
        task = self.task
        here = location(state, task.actor)
        carried = held(task, state)
        done = satisfied(task, state)
        options = {}
        if carried is not None and not any(carried in chain(state, obj) for obj, _ in task.goals):
            # Free the single gripper before trying to deliver unrelated cargo.
            goal = next((obj for obj, _ in task.goals if obj not in done), None)
            return () if goal is None else (Option(goal, carried, (Action("drop", carried),)),)
        for goal, dest in task.goals:
            if goal in done:
                continue
            ancestors = chain(state, goal)
            if carried is not None:
                candidates = [carried] if carried in ancestors else []
            else:
                candidates = ancestors if self.bundle else (goal,)
            for cargo in candidates:
                if cargo == task.actor or any(cargo in chain(state, x) for x in done):
                    continue
                source = location(state, cargo)
                if source == 4:
                    continue
                for approach in self.paths(here, source):
                    pickup = () if carried is not None else (Action("pick", cargo),)
                    for route in self.paths(source, dest):
                        steps = approach + pickup + route + (Action("drop", cargo),)
                        options.setdefault(steps, Option(goal, cargo, steps))
        return tuple(options.values())

    def predict(self, state, action):
        return self.transitions(state)[action]

    @torch.no_grad()
    def _transitions(self, state):
        n = len(state)
        actor = self.task.actor
        here = location(state, actor)
        actions = [Action("walk", a+b-here) for a, b in self.task.doors if here in (a,b)]
        cargo = held(self.task, state)
        if cargo is not None:
            actions.append(Action("drop", cargo))
        else:
            actions.extend(Action("pick", i) for i in range(n)
                           if i != actor and location(state, i) == here)
        events = [event_tensor(a.verb, actor, n+4 if a.verb == "walk" else a.arg,
                               n+a.arg if a.verb == "walk" else n+4) for a in actions]
        p = torch.tensor([state]).expand(len(actions), -1)
        self.network_calls += 1
        after, _ = self.model.step(p, torch.zeros_like(p).bool(), torch.tensor(events))
        return {a: tuple(row) for a, row in zip(actions, after.tolist())}

    def strategy(self, state, option):
        task = self.task
        carried = held(task, state)
        context = (location(state, task.actor), carried is not None,
                   sorted((location(state, obj), dest, len(chain(state, obj)))
                          for obj, dest in task.goals if obj not in satisfied(task, state)))
        # Distinguish a container from its individual contents even for equal grips.
        coverage = sorted((room, chain(state, obj).index(option.cargo))
                          for obj, room in task.goals if option.cargo in chain(state, obj))
        choice = (task.grips[option.cargo], coverage, dict(task.goals)[option.goal],
                  tuple(step.arg for step in option.steps if step.verb == "walk"))
        return str(context), str(choice)

    def recall(self, initial, horizon):
        """Check a remembered successful sequence against today's map, risks and budget."""
        state, left, first = initial, horizon, None
        while len(satisfied(self.task, state)) < len(self.task.goals):
            eligible = []
            for option in self.options(state):
                context, signature = self.strategy(state, option)
                count = self.memory.strategies.get(context, {}).get(signature, 0)
                if count and len(option.steps) <= left:
                    eligible.append((count, option))
            for _, option in sorted(eligible, key=lambda pair: -pair[0]):
                after = state
                for action in option.steps:
                    if self.rate(context_key(self.task, after, action)) < .8:
                        break
                    after = self.predict(after, action)
                else:
                    if satisfied(self.task, after) > satisfied(self.task, state):
                        first = first or option
                        left -= len(option.steps)
                        state = after
                        break
            else:
                return None
        return first

    def decide(self, initial, horizon):
        task = self.task
        ready = len(task.goals)
        @lru_cache(None)
        def solve(state, left):
            done = satisfied(task, state)
            if len(done) == ready:
                return 1., None
            best = len(done)*.04/ready
            choice = None
            best_count = -1
            for option in self.options(state):
                if len(option.steps) > left:
                    continue
                value, reach, current = 0., 1., state
                for offset, action in enumerate(option.steps):
                    key = context_key(task, current, action)
                    p = self.rate(key)
                    value -= reach * .002
                    if p < 1:
                        # Failure consumes a turn and preserves the pre-action world.
                        value += reach*(1-p)*solve(current, left-offset-1)[0]
                    reach *= p
                    current = self.predict(current, action)
                value += reach*solve(current, left-len(option.steps))[0]
                context, signature = self.strategy(state, option)
                count = self.memory.strategies.get(context, {}).get(signature, 0)
                if value > best + 1e-10 or (abs(value-best) < 1e-10 and count > best_count):
                    best, choice, best_count = value, option, count
            return best, choice

        value, option = solve(initial, horizon)
        return option, value, solve.cache_info().currsize


def execute(search, environment, repair=True, reuse=False):
    """Environment callback returns the observed graph and action outcome."""
    task = search.task
    state = task.initial
    search.local_failures.clear()
    trace, decisions = [], []
    failures = switches = repairs = recalled = nodes = 0
    previous = None
    reused = 0
    while len(trace) < task.budget and len(satisfied(task, state)) != len(task.goals):
        left = task.budget-len(trace)
        option = search.recall(state, left) if reuse and not failures else None
        if option is None:
            option, value, expanded = search.decide(state, left)
        else:
            value, expanded = None, 0
            reused += 1
        nodes += expanded
        if option is None:
            break
        context, signature = search.strategy(state, option)
        recalled += int(signature in search.memory.strategies.get(context, {}))
        if previous is not None:
            repairs += 1
            switches += int(previous != option.steps[0])
        previous = None
        completed = True
        for action in option.steps:
            key = context_key(task, state, action)
            predicted = search.predict(state, action)
            observed, worked = environment(state, action)
            trace.append(dict(step=len(trace)+1, goal=option.goal, cargo=option.cargo,
                              action=action.verb, arg=action.arg, context=key,
                              estimated_success=round(search.rate(key), 5),
                              plan_value=None if value is None else round(value, 5), worked=worked,
                              predicted=list(predicted), observed=list(observed)))
            search.memory.observe(key, worked)
            search.local_failures[key] = 0 if worked else search.local_failures[key]+1
            state = tuple(observed)
            if not worked or state != predicted:
                failures += int(not worked)
                completed = False
                previous = action
                break
        if completed:
            decisions.append((context, signature))
        elif not repair:
            break
    success = len(satisfied(task, state)) == len(task.goals)
    if success:
        reason = "delivered"
    elif not repair and failures:
        reason = "stopped_after_failure"
    elif len(trace) >= task.budget:
        reason = "budget_exhausted"
    elif any(location(state, i) == 4 for i, _ in task.goals):
        reason = "unknown_location"
    else:
        reason = "no_viable_subplan"
    search.memory.finish(decisions, success)
    return dict(success=success, reason=reason, steps=len(trace), reused=reused, failures=failures, repairs=repairs,
                switched=switches, recalled=recalled, expanded=nodes,
                network_calls=search.network_calls, trace=trace, final=state)
