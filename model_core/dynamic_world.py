"""Versioned location memory. Learned retrieval is kept separate from event semantics."""
from dataclasses import asdict, dataclass, replace
import re

import torch

from model_core.event_reader import FILLERS, INDEX, PRONOUNS
from model_core.language_workspace import CAPACITY, ROOMS


@dataclass(frozen=True)
class Question:
    name: str
    time: str = "now"
    step: int = 0


def question(text):
    match = re.fullmatch(
        r"where (?:is|was) (?:the )?([a-z][a-z0-9_-]*)(?: (now|initially|previously|"
        r"(?:before|after) (?:event|step) ([0-9]{1,3})))?\??", text.strip().lower())
    if not match:
        raise ValueError("Ask where an object is, optionally before or after event N")
    name, when, step = match.groups()
    if " was " in text.lower() and not when:
        raise ValueError("Specify initially, previously, before event N or after event N")
    return Question(name, (when or "now").split()[0], int(step or 0))


class Retrieval:
    """Cache identical numeric reads only while weights and read budget are fixed."""
    def __init__(self, workspace, single=False):
        self.model = workspace.eval()
        self.single = single
        self.cache = {}

    @torch.no_grad()
    def locate(self, edges, name):
        # A missing endpoint has no valid room class. Never classify an open chain.
        known = set(ROOMS)
        for _ in range(len(edges)):
            extended = known | {obj for obj, parent in edges.items() if parent in known}
            if extended == known:
                break
            known = extended
        if name not in known or name in ROOMS:
            return None, 0
        names = list(dict.fromkeys([*edges, *edges.values()]))
        objects = [v for v in names if v not in ROOMS]
        index = {obj: i for i, obj in enumerate(objects)}
        index.update({room: CAPACITY+i for i, room in enumerate(ROOMS)})
        parents = list(range(CAPACITY))
        for obj, target in edges.items():
            parents[index[obj]] = index[target]
        key = (index[name], *parents)
        if key not in self.cache:
            ids = torch.tensor([key])
            if self.single:
                # Equivalent to a single fixed read without changing the loaded model.
                logits, _ = self.model.adaptive(ids, limit=1)
                reads = 1
            else:
                logits, used = self.model.adaptive(ids, limit=CAPACITY)
                reads = int(used.item())
            if len(self.cache) >= 8192:
                self.cache.clear()
            self.cache[key] = (ROOMS[int(logits.argmax())], reads)
        return self.cache[key]


class Timeline:
    """One story. Each successful action creates an independent snapshot."""
    def __init__(self, retrieval, pronouns=None):
        self.retrieval = retrieval
        self.pronouns = dict(pronouns or {})
        if any(p not in PRONOUNS for p in self.pronouns.values()):
            raise ValueError("Use he, she or they for pronoun declarations")
        self.people = []
        self.focus = ""
        self.events = []
        self.states = [{}]
        self.hidden = [frozenset()]
        self.entities = set()

    def resolve(self, word):
        if word == "it":
            if not self.focus:
                raise ValueError("No focused object for it")
            return self.focus
        if word in PRONOUNS:
            candidates = [p for p in self.people if word == "they" or self.pronouns.get(p, word) == word]
            if not candidates:
                raise ValueError("No compatible person for " + word)
            if word != "they" and len(candidates) > 1:
                raise ValueError("Ambiguous personal pronoun " + word)
            return candidates[-1]
        return word

    def apply(self, raw):
        event = replace(raw, agent=self.resolve(raw.agent), item=self.resolve(raw.item),
                        target=self.resolve(raw.target))
        a, x, y, op = event.agent, event.item, event.target, event.action
        if raw.agent == "it" or (raw.item in PRONOUNS and raw.action != "place"):
            raise ValueError("Expected a personal subject and object reference")
        if a in ROOMS or x in ROOMS or (a and a == x) or (x and x == y):
            raise ValueError("Invalid agent or affected object")
        names = self.entities | ({a, x, y} - set(ROOMS) - {""})
        if len(names) > CAPACITY:
            raise ValueError("Too many named entities")
        edges = self.states[-1].copy()
        hidden = set(self.hidden[-1])
        if event.source:
            if event.source not in ROOMS:
                raise ValueError("Starting location must be a supported room")
            known_room, _ = self.retrieval.locate(edges, x)
            if known_room and known_room != event.source:
                raise ValueError("Starting room contradicts known location")
        if event.empty and x in edges.values():
            raise ValueError("Container described as empty still has contents")
        if op == "place" and x in self.people and y not in ROOMS:
            raise ValueError("A known person cannot be stored in a container")
        if op in ("place", "move"):
            if op == "place" and x in edges and edges[x] != y:
                raise ValueError("Conflicting facts require an explicit movement")
            edges[x] = y
        elif op == "carry":
            if y not in ROOMS:
                raise ValueError("Carrying requires a destination room")
            edges[a], edges[x] = y, a
        elif op == "walk":
            if y not in ROOMS:
                raise ValueError("Walking requires a destination room")
            edges[a] = y
        elif op == "pick":
            edges[x] = a
        elif op == "give":
            if y in ROOMS or y == a or edges.get(x) != a:
                raise ValueError("Only a holder can give an object to another person")
            edges[x] = y
        elif op in ("drop", "remove"):
            if op == "drop" and edges.get(x) != a:
                raise ValueError("Drop requires a known holder")
            if op == "remove" and (x not in edges or edges[x] in ROOMS or (y and edges[x] != y)):
                raise ValueError("Removal source does not match known containment")
            room, _ = self.retrieval.locate(edges, x)
            if room is None:
                edges.pop(x, None)
            else:
                edges[x] = room
        elif op == "hide":
            hidden.add(x)
        elif op == "lose":
            edges.pop(x, None)
            hidden.discard(x)
        else:
            raise ValueError("Unsupported action")
        if op not in ("hide", "lose") and x:
            hidden.discard(x)
        for start in (a, x):
            node, seen = start, set()
            while node in edges:
                if node in seen:
                    raise ValueError("Containment cycle")
                seen.add(node)
                node = edges[node]
        for person in (a, y if op == "give" else "", x if x in self.pronouns else ""):
            if person and person not in self.people:
                self.people.append(person)
        if a:
            self.people.remove(a)
            self.people.append(a)
        if x and x not in self.people:
            self.focus = x
        self.entities = names
        self.events.append(event)
        self.states.append(edges)
        self.hidden.append(frozenset(hidden))

    def interpret(self, reader, text):
        """Resolve a fully named reference to an event, rejecting repeated matches."""
        relative = re.fullmatch(r"where was (?:the )?([a-z][a-z0-9_-]*) "
                                r"(one|two|three|[0-9]{1,3}) (?:actions?|events?) ago",
                                text.strip().lower().rstrip("?"))
        if relative:
            name, amount = relative.groups()
            n = int(amount) if amount.isdigit() else {"one": 1, "two": 2, "three": 3}[amount]
            if not 1 <= n <= len(self.events):
                raise ValueError("Relative time outside story")
            return Question(name, "before", len(self.events)-n+1)
        try:
            return question(text)
        except ValueError:
            match = re.fullmatch(
                r"where was (?:the )?([a-z][a-z0-9_-]*) (before|after) (.+)",
                text.strip().lower().rstrip("?"))
            if not match:
                raise
        name, when, clause = match.groups()
        anchors = reader.read(clause)
        if len(anchors) != 1:
            raise ValueError("Specify a single event")
        anchor = anchors[0]
        fields = ("action", "agent", "item", "target")
        matches = [i for i, event in enumerate(self.events, 1)
                   if all(getattr(event, k) == getattr(anchor, k) for k in fields)]
        if len(matches) != 1:
            raise ValueError("Name one unique event without pronouns or use its number")
        return Question(name, when, matches[0])

    def query(self, q):
        name = self.resolve(q.name)
        step = len(self.events)
        if q.time in ("before", "after"):
            if not 1 <= q.step <= step:
                raise ValueError("Event index outside story")
            step = q.step - int(q.time == "before")
        elif q.time in ("initially", "previously"):
            current = self.retrieval.locate(self.states[-1], name)[0]
            candidates = range(1, step+1) if q.time == "initially" else range(step-1, 0, -1)
            step = 0
            for i in candidates:
                room, _ = self.retrieval.locate(self.states[i], name)
                if room and (q.time == "initially" or room != current):
                    step = i
                    break
        elif q.time != "now":
            raise ValueError("Unknown temporal selector")
        room, reads = self.retrieval.locate(self.states[step], name)
        return dict(name=name, step=step, room=room, reads=reads, hidden=name in self.hidden[step],
                    status="known" if room else "unknown")

    def trace(self):
        return [dict(step=i, **asdict(event), locations=self.states[i].copy(),
                     hidden=sorted(self.hidden[i])) for i, event in enumerate(self.events, 1)]


def normalize_names(story, queries):
    """Resolve explicit story-wide aliases and limited adjective-noun names."""
    colors = r"red|blue|green|black|yellow|white"
    def compound(text):
        return re.sub(rf"\b({colors})\s+([a-z][a-z0-9_-]*)\b", r"\1_\2", text.lower())

    aliases, clauses = {}, []
    reserved = set(ROOMS) | set(INDEX) | FILLERS | PRONOUNS | {"it"}
    for clause in compound(story).split("."):
        match = re.fullmatch(r"(?:the )?([a-z][a-z0-9_-]*) is (?:also )?called ([a-z][a-z0-9_-]*)",
                             clause.strip())
        if not match:
            clauses.append(clause)
            continue
        name, alias = match.groups()
        if (name in reserved or alias in reserved or alias in aliases or name == alias
                or name in aliases or alias in aliases.values()):
            raise ValueError("Invalid or conflicting alias")
        aliases[alias] = name

    def bind(text):
        return re.sub(r"[a-z][a-z0-9_-]*", lambda m: aliases.get(m[0], m[0]), text)
    return bind(".".join(clauses)), [bind(compound(q)) for q in queries], aliases


@torch.no_grad()
def ask(reader, renderer, retrieval, story, queries, pronouns=None):
    story, normalized, aliases = normalize_names(story, queries)
    bindings = {aliases.get(name, name): value for name, value in (pronouns or {}).items()}
    timeline = Timeline(retrieval, bindings)
    for event in reader.read(story):
        timeline.apply(event)
    answers = []
    for text, canonical in zip(queries, normalized):
        q = timeline.interpret(reader, canonical)
        result = timeline.query(q)
        name, room = result["name"], result["room"]
        if room:
            response = renderer.render(torch.tensor([ROOMS.index(room)]), [name])[0]
            if q.time != "now":
                response = response.replace(" is ", " was ", 1)
        else:
            response = f"The location of {name} is unknown."
        answers.append(dict(question=text, answer=response.replace("_", " "), **result))
    return dict(aliases=aliases, events=timeline.trace(), answers=answers)
