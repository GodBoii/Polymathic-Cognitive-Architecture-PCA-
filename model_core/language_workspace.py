"""Supervised word roles, discrete entity binding, frozen recurrent reads and answer generation."""
import re
from dataclasses import dataclass

import torch
from torch import nn

from model_core.addressed_workspace import AddressedWorkspace

ROOMS = ("kitchen", "hall", "garden", "office")
CAPACITY = 20
LENGTH = 14
VOCAB = ("<pad>", "<name>", "the", "is", "inside", "in", "contains", "holds", "a",
         "where", "located", "can", "i", "find", "which", "room", "has", "sits",
         "currently", "you", "will", "there", "an", "does", "contain", "keeps")
WORDS = {word: i for i, word in enumerate(VOCAB)}
OUTPUT = ("<start>", "<copy>", "is", "in", "the", *ROOMS, ".")
IGNORE, CHILD, PARENT, QUERY = range(4)


def tokenize(sentence):
    words = sentence.lower().strip().rstrip(".?").split()
    if not 1 <= len(words) <= LENGTH or any(not re.fullmatch(r"[a-z][a-z0-9_-]*", w) for w in words):
        raise ValueError("Expected short clauses with single-word names")
    return words


def features(words):
    return [WORDS.get(w, 1) for w in words] + [0] * (LENGTH - len(words))


class ReaderRenderer(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(len(VOCAB), 24, padding_idx=0)
        self.reader = nn.GRU(24, 32, bidirectional=True, batch_first=True)
        self.roles = nn.Linear(64, 4)
        self.room = nn.Embedding(len(ROOMS), 32)
        self.output_word = nn.Embedding(len(OUTPUT), 16)
        self.decoder = nn.GRU(16, 32, batch_first=True)
        self.head = nn.Linear(32, len(OUTPUT))

    def forward(self, ids):
        return self.roles(self.reader(self.word(ids))[0])

    def predict_roles(self, ids, constrained=True):
        tags = self(ids).argmax(-1)
        # Function words and padding cannot be entity mentions.
        return tags.masked_fill(ids != WORDS["<name>"], IGNORE) if constrained else tags

    def decode(self, rooms, prefix):
        states, _ = self.decoder(self.output_word(prefix), self.room(rooms).unsqueeze(0))
        return self.head(states)

    def render(self, rooms, names):
        prefix = rooms.new_zeros((len(rooms), 1))
        for _ in range(6):
            token = self.decode(rooms, prefix)[:, -1].argmax(-1, keepdim=True)
            prefix = torch.cat((prefix, token), dim=1)
        return [" ".join(name if i == 1 else OUTPUT[i] for i in ids).replace(" .", ".")
                for ids, name in zip(prefix[:, 1:].tolist(), names)]


@dataclass
class Parsed:
    facts: dict
    query: str
    ids: list


def parse(clauses, predictions):
    facts = {}
    query = None
    for words, tags in zip(clauses, predictions, strict=True):
        roles = [(tag, word) for word, tag in zip(words, tags) if tag != IGNORE]
        if any(w not in WORDS and tag == IGNORE for w, tag in zip(words, tags)):
            raise ValueError("Unassigned word or unsupported sentence")
        if any(w in WORDS for _, w in roles):
            raise ValueError("Expected object names outside the grammar vocabulary")
        if [tag for tag, _ in roles] == [QUERY] and query is None:
            query = roles[0][1]
        elif sorted(tag for tag, _ in roles) == [CHILD, PARENT]:
            pair = dict(roles)
            child, parent = pair[CHILD], pair[PARENT]
            if child in ROOMS or (child in facts and facts[child] != parent):
                raise ValueError("Invalid or conflicting location")
            facts[child] = parent
        else:
            raise ValueError("Could not resolve a unique question and one relation per fact")
    if not 1 <= len(facts) <= CAPACITY or query not in facts:
        raise ValueError("Unresolved question or too many objects")
    index = {name: i for i, name in enumerate(facts)}
    index.update({room: CAPACITY+i for i, room in enumerate(ROOMS)})
    edges = list(range(CAPACITY))
    for name, parent in facts.items():
        if parent not in index:
            raise ValueError("Missing location for " + parent)
        edges[index[name]] = index[parent]
    # Reject cycles anywhere without computing the answer to the query.
    remaining = set(facts)
    while remaining:
        pending = {name for name in remaining if facts[name] in remaining}
        if remaining == pending:
            raise ValueError("Cyclic locations")
        remaining = pending
    return Parsed(facts, query, [index[query], *edges])


def clauses_from_text(text):
    sentences = [s.strip() for s in re.split(r"[.?]", text) if s.strip()]
    if not 2 <= len(sentences) <= CAPACITY + 1:
        raise ValueError("Expected facts separated by periods and one question")
    return [tokenize(s) for s in sentences]


def load_models(language_path, workspace_path):
    language = ReaderRenderer()
    payload = torch.load(language_path, map_location="cpu", weights_only=True)
    if payload["vocab"] != VOCAB or payload["output"] != OUTPUT:
        raise ValueError("Checkpoint vocabulary mismatch")
    language.load_state_dict(payload["state"])
    workspace = AddressedWorkspace(1, CAPACITY, len(ROOMS))
    workspace.load_state_dict(torch.load(workspace_path, map_location="cpu", weights_only=True))
    return language.eval(), workspace.eval()


@torch.no_grad()
def answer(language, workspace, text):
    clauses = clauses_from_text(text)
    predictions = language.predict_roles(torch.tensor([features(c) for c in clauses]))
    parsed = parse(clauses, predictions.tolist())
    logits, reads = workspace.adaptive(torch.tensor([parsed.ids]), limit=CAPACITY)
    room = logits.argmax(-1)
    return dict(facts=parsed.facts, query=parsed.query, reads=int(reads.item()),
                room=ROOMS[room.item()], answer=language.render(room, [parsed.query])[0])
