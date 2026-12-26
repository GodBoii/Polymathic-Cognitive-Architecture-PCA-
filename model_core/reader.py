"""A question-conditioned recurrent pointer over the original passage."""
import re
import zlib

import torch
from torch import nn


def words(text):
    return list(re.finditer(r"\w+|[^\w\s]", text))


def features(context, question):
    tokens = words(context)
    q = [m.group().casefold() for m in words(question)]
    if not tokens or not q or len(tokens) > 512:
        raise ValueError("Expected a question and 1-512 passage tokens")
    def index(word):
        return 1 + zlib.crc32(word.encode()) % 16384
    query = set(q)
    rows = []
    for t in tokens:
        w = t.group()
        lower = w.casefold()
        rows.append([index(lower), int(lower in query), int(w[0].isupper()), int(w.isdigit()),
                     int(not w.isalnum()), int(w.isupper()), min(len(w), 12)])
    return rows, [index(w) for w in q[:32]], tokens


def batch(items, device):
    def pad(values):
        return nn.utils.rnn.pad_sequence([torch.as_tensor(v) for v in values], batch_first=True).to(device)
    return pad([x[0] for x in items]), pad([x[1] for x in items])


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16385, 48, padding_idx=0)
        self.question = nn.GRU(48, 48, batch_first=True, bidirectional=True)
        self.passage = nn.GRU(48+6+96, 64, batch_first=True, bidirectional=True)
        self.initial = nn.Linear(96, 128)
        self.keys = nn.Linear(128, 128)
        self.read = nn.Linear(128, 2)
        self.update = nn.GRUCell(256, 128)
        self.dropout = nn.Dropout(.2)

    def forward(self, x, q, steps=4, tolerance=None):
        return self.inspect_passage(x, q, steps, tolerance)[0]

    def inspect_passage(self, x, q, steps=4, tolerance=None):
        if not 1 <= steps <= 8:
            raise ValueError("Use between one and eight reads")
        mask = x[:, :, 0].eq(0)
        def encode(layer, inputs, valid):
            packed = nn.utils.rnn.pack_padded_sequence(inputs, valid.sum(1).cpu(),
                                                       batch_first=True, enforce_sorted=False)
            return nn.utils.rnn.pad_packed_sequence(layer(packed)[0], batch_first=True)[0]
        question = encode(self.question, self.dropout(self.embed(q)), q.ne(0))[:, 0]
        inputs = torch.cat((self.dropout(self.embed(x[:, :, 0])), x[:, :, 1:].float(),
                            question[:, None].expand(-1, x.size(1), -1)), 2)
        values = encode(self.passage, inputs, ~mask)
        keys = self.keys(self.dropout(values))
        state = self.initial(question)
        history = []
        for _ in range(steps):
            logits = self.read(torch.tanh(keys + state[:, None])).transpose(1, 2)
            logits = logits.masked_fill(mask[:, None], -1e4)
            weights = logits.softmax(-1)
            history.append(logits)
            if tolerance is not None and len(history) > 1:
                change = (weights-history[-2].softmax(-1)).abs().sum(-1)
                if change.max() <= tolerance:
                    break
            state = self.update((weights @ values).flatten(1), state)
        return history, values, question


def span(logits):
    n = logits.size(-1)
    pos = torch.arange(n, device=logits.device)
    width = pos[None, :] - pos[:, None]
    joint = logits[:, 0, :, None] + logits[:, 1, None, :]
    best = joint.masked_fill((width < 0) | (width >= 32), -torch.inf).flatten(1).argmax(1)
    return torch.stack((best//n, best%n), 1)


@torch.inference_mode()
def extract(model, context, question):
    item = features(context, question)
    history = model(*batch([item], next(model.parameters()).device), tolerance=.08)
    start, end = span(history[-1])[0].tolist()
    tokens = item[2]
    return context[tokens[start].start():tokens[end].end()], len(history)
