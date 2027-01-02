"""Small parametric byte decoder for short answers. Inference needs only weights."""
import re
import zlib

import torch
from torch import nn

WIDTH = 8192
LIMIT = 40


def features(questions):
    """Hash word and character features. No subject list or answer catalog is used."""
    rows = []
    for question in questions:
        words = re.findall(r"\w+", question.casefold())
        if not words or len(question) > 512:
            raise ValueError("Expected a short nonempty question")
        terms = words + [a+" "+b for a,b in zip(words, words[1:])]
        terms += [w[i:i+3] for w in words for i in range(len(w)-2)]
        rows.append(torch.tensor([1+zlib.crc32(t.encode())%(WIDTH-1) for t in terms]))
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)


def targets(answers):
    rows = []
    for answer in answers:
        sequence = list(answer.encode("utf8"))
        if not 0 < len(sequence) < LIMIT:
            raise ValueError("Answer exceeds decoder capacity")
        rows.append(sequence+[256]+[-100]*(LIMIT-1-len(sequence)))
    return torch.tensor(rows)


class TopicDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.EmbeddingBag(WIDTH, 128, padding_idx=0, mode="sum")
        self.hidden = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(),
                                    nn.Linear(256, 128), nn.LayerNorm(128))
        self.output = nn.Linear(128, LIMIT*257)

    def forward(self, ids):
        return self.output(self.hidden(self.words(ids))).view(len(ids), LIMIT, 257)

    @torch.inference_mode()
    def answer(self, questions):
        scores = self(features(questions).to(self.output.weight.device))
        return self.decode(scores)

    @staticmethod
    def decode(scores):
        values, indices = scores.log_softmax(-1).max(-1)
        answers = []
        for tokens, confidence in zip(indices.tolist(), values.tolist(), strict=True):
            if 256 not in tokens or tokens[0] == 256:
                answers.append(("Unknown", 0.))
                continue
            end = tokens.index(256)
            try:
                answer = bytes(tokens[:end]).decode("utf8")
            except UnicodeDecodeError:
                answer = "Unknown"
            if not answer.isprintable() or not answer.strip():
                answer = "Unknown"
            answers.append((answer, float(torch.tensor(min(confidence[:end+1])).exp())))
        return answers
