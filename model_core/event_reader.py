"""Learn event types and word roles from single-clause supervision."""
import random
import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


# A = agent, X = affected entity, Y = destination or previous container.
FORMS = {
    "place": ("a X is inside a Y", "the X is in the Y", "X is inside Y", "Y contains X",
              "the Y holds the X", "the X sits in Y", "X is in Y", "the Y contains the X"),
    "move": ("A moves the X to the Y", "A puts X in Y", "A moves X into Y",
             "A places the X inside the Y", "A puts the X into the Y", "A moved X to Y"),
    "carry": ("A carries the X into the Y", "A takes X to Y", "A carries X to Y",
              "A takes the X to the Y", "A carried the X to Y", "A took X into Y"),
    "walk": ("A walks to the Y", "A goes to Y", "A enters the Y", "A went into Y"),
    "pick": ("A picks up the X", "A grabs X", "A picked up X"),
    "drop": ("A drops the X", "A releases X", "A dropped X"),
    "remove": ("A removes the X", "A removes X from Y", "A removes the X from the Y",
               "A removed X", "A removed X from the Y"),
    "give": ("A gives the X to Y", "A hands X to Y", "A gave X to Y"),
    "hide": ("A hides the X", "A covers X", "A hid X"),
    "lose": ("A loses the X", "A lost X", "the X disappears"),
}
ACTIONS = tuple(FORMS)
ROLES = ("-", "A", "X", "Y")
FILLERS = {"the", "a", "an", "empty", "then", "now", "later"}
VOCAB = ("<pad>", "<entity>", *sorted({w for forms in FORMS.values() for form in forms
                                        for w in form.split() if w not in ROLES and w not in FILLERS}))
INDEX = {word: i for i, word in enumerate(VOCAB)}
PRONOUNS = {"he", "she", "they"}
LIMIT = 9
# Normalize common inflections to observed vocabulary without changing checkpoints.
INFLECTIONS = {"walked": "walks", "entered": "enters", "handed": "hands", "grabbed": "grabs",
               "released": "releases", "placed": "places", "covered": "covers", "put": "puts",
               "disappeared": "disappears", "contained": "contains", "held": "holds"}


@dataclass(frozen=True)
class Event:
    action: str
    agent: str = ""
    item: str = ""
    target: str = ""
    empty: bool = False
    source: str = ""


BASE_VERBS = {"enter": "enters", "go": "goes", "walk": "walks", "move": "moves",
              "carry": "carries", "take": "takes", "drop": "drops", "pick": "picks",
              "remove": "removes", "give": "gives", "hand": "hands", "hide": "hides",
              "lose": "loses", "release": "releases", "place": "places", "grab": "grabs"}


def encode(words):
    if not 1 <= len(words) <= LIMIT:
        raise ValueError("Unsupported clause length")
    return [INDEX.get(w, 1) for w in words] + [0]*(LIMIT-len(words))


def split_events(text):
    clauses = []
    for sentence in text.lower().split("."):
        if not sentence.strip():
            continue
        for i, part in enumerate(re.split(r"\s+and\s+", sentence.strip())):
            words = part.split()
            if not words or any(not re.fullmatch("[a-z][a-z0-9_-]*", w) for w in words):
                raise ValueError("Use one-word names and period-separated events")
            if set(words) & {"no", "never", "not", "neither", "maybe", "or", "if", "unless", "without"}:
                raise ValueError("Negation, conditional or uncertain event")
            tokens = [INFLECTIONS.get(w, w) for w in words if w not in FILLERS]
            if not tokens:
                raise ValueError("Missing action")
            if i and tokens[0] in INDEX.keys() | BASE_VERBS.keys():
                tokens.insert(0, "they")
            if len(tokens) > 1 and tokens[0] == "they":
                tokens[1] = BASE_VERBS.get(tokens[1], tokens[1])
            if len(tokens) == 4 and tokens[1] == "puts" and tokens[-1] == "down":
                tokens = [tokens[0], "drops", tokens[2]]
            if "empty" in words and (words[-1] == "empty" or words.count("empty") > 1):
                raise ValueError("Unclear empty modifier")
            source = ""
            # Explicitly normalize passive motion and an optional starting room.
            if (len(tokens) >= 7 and tokens[1] == "is" and tokens[2] in {"carried", "moved", "taken"}
                    and tokens[3] == "by"):
                verb = "took" if tokens[2] == "taken" else tokens[2]
                tokens = [tokens[4], verb, tokens[0], *tokens[5:]]
            if (len(tokens) == 7 and tokens[1] in {"moves", "moved", "carries", "carried", "takes", "took"}
                    and tokens[3] == "from" and tokens[5] in {"to", "into"}):
                source = tokens[4]
                tokens = tokens[:3] + tokens[5:]
            clauses.append((tokens, words[words.index("empty")+1] if "empty" in words else "", source))
    if len(clauses) > 100:
        raise ValueError("At most 100 events")
    return clauses


class EventReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), 24, padding_idx=0)
        self.gru = nn.GRU(24, 32, batch_first=True, bidirectional=True)
        self.action = nn.Linear(64, len(ACTIONS))
        self.role = nn.Linear(64, len(ROLES))

    def forward(self, ids):
        hidden, _ = self.gru(self.emb(ids))
        mask = (ids != 0).unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return self.action(pooled), self.role(hidden)

    def read(self, text):
        return self.read_many([text])[0]

    @torch.no_grad()
    def read_many(self, texts):
        stories = [split_events(text) for text in texts]
        patterns = list(dict.fromkeys(tuple(encode(words)) for story in stories for words, _, _ in story))
        if not patterns:
            return [[] for _ in stories]
        actions, roles = self(torch.tensor(patterns))
        probs, selected = actions.softmax(-1).max(-1)
        lookup = dict(zip(patterns, zip(probs.tolist(), selected.tolist(), roles.argmax(-1).tolist())))
        return [self._bind(clauses, lookup) for clauses in stories]

    def _bind(self, clauses, lookup):
        events = []
        for words, empty, source in clauses:
            confidence, label, tags = lookup[tuple(encode(words))]
            if confidence < .8:
                raise ValueError("Uncertain action")
            action = ACTIONS[label]
            mentions = {}
            for word, tag in zip(words, tags):
                if word in INDEX:
                    continue
                label = ROLES[tag]
                if label == "-" or label in mentions:
                    raise ValueError("Unclear participant roles")
                mentions[label] = word
            valid = [{w for w in form.split() if w in ROLES} for form in FORMS[action]]
            if set(mentions) not in valid:
                raise ValueError("Incomplete action")
            event = Event(action, mentions.get("A", ""), mentions.get("X", ""),
                          mentions.get("Y", ""), bool(empty), source)
            if empty and empty != event.item:
                raise ValueError("Only the affected object can be described as empty")
            events.append(event)
        return events


def train_reader(seed, steps=300):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = EventReader()
    opt = torch.optim.AdamW(model.parameters(), lr=.005)
    examples = []
    for action, forms in FORMS.items():
        for form in forms:
            words = [w for w in form.split() if w not in FILLERS]
            tags = [ROLES.index(w) if w in ROLES else 0 for w in words]
            examples.append((encode(words), ACTIONS.index(action), tags + [-100]*(LIMIT-len(words))))
    for _ in range(steps):
        x, a, r = (torch.tensor(z) for z in zip(*rng.choices(examples, k=64)))
        action, role = model(x)
        loss = F.cross_entropy(action, a) + F.cross_entropy(role.transpose(1, 2), r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def save_reader(model, path):
    torch.save(dict(vocab=VOCAB, actions=ACTIONS, state=model.state_dict()), path)


def load_reader(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if (data["vocab"], data["actions"]) != (VOCAB, ACTIONS):
        raise ValueError("Event checkpoint schema mismatch")
    reader = EventReader()
    reader.load_state_dict(data["state"])
    return reader.eval()
