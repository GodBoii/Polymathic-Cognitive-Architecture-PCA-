"""Learn the question operation, then compose independent recurrent memory reads."""
import hashlib
import re
import zlib

import torch
from torch import nn

KINDS = ("number", "planet", "book", "paper", "capital", "symbol")
PROMPTS = {
    "number": "What is the atomic number of {}?",
    "symbol": "What is the chemical symbol for {}?",
    "planet": "In what year was {} discovered?",
    "book": "Who wrote {}?",
    "paper": "What year was {} published?",
    "capital": "What is the capital of {}?",
}
OPS = ("unknown", "higher", "lower", "gap", "sum", "higher_symbol", "lower_symbol",
       "earlier", "later", "years", "same_author", "alphabetical")
WIDTH = 2048
TOKEN = re.compile(r"[\w]+(?:[-.][\w]+)*")


def fingerprint(text):
    value = " ".join(text.casefold().split())
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") >> 1


def encode(texts, device):
    result = torch.zeros(len(texts), WIDTH)
    for i, text in enumerate(texts):
        words = re.findall(r"\w+", text.casefold())
        terms = words + [a+" "+b for a,b in zip(words, words[1:])]
        result[i, [zlib.crc32(s.encode()) % WIDTH for s in terms]] = 1.
    return result.to(device)


def compatible(op, masked):
    """Keep unsupported quantities from being silently treated as known ones."""
    text = masked.casefold()
    if re.search(r"\b(not|never|except|neither|mass|weight|temperature|population|melting|heavier)\b", text):
        return False
    if op in ("higher", "lower", "higher_symbol", "lower_symbol", "sum", "gap"):
        if not re.search(r"\batomic numbers?\b", text):
            return False
        if ("symbol" in text) != op.endswith("_symbol"):
            return False
        if re.search(r"\b(higher|greater|larger|highest|biggest)\b", text) and not op.startswith("higher"):
            return False
        if re.search(r"\b(lower|smaller|lesser|lowest|smallest)\b", text) and not op.startswith("lower"):
            return False
        return True
    if op in ("earlier", "later", "years"):
        return ("discover" in text) != ("publish" in text or "publication" in text)
    if op == "alphabetical":
        return "capital" in text and "alphabet" in text
    return op == "same_author" and any(t in text for t in ("author", "writer", "write", "written"))


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.program = nn.Sequential(nn.Linear(WIDTH, 96), nn.GELU(), nn.Linear(96, len(OPS)))
        # Membership only. No subject names or factual answers are stored here.
        self.register_buffer("coverage", torch.zeros(8192, 2, dtype=torch.long))
        self._index = None

    def register(self, rows):
        mask = {}
        for kind, subject, _ in rows:
            code = fingerprint(subject)
            mask[code] = mask.get(code, 0) | (1 << KINDS.index(kind))
        if not mask or len(mask)>len(self.coverage):
            raise ValueError("Invalid coverage size")
        self.coverage.zero_()
        self.coverage[:len(mask)] = self.coverage.new_tensor(list(mask.items()))
        self._index = None

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._index = None

    def supports(self, subject, kind):
        return bool(self.mask(subject) & (1 << KINDS.index(kind)))

    def mask(self, subject):
        if self._index is None:
            self._index = dict(self.coverage.tolist())
        return self._index.get(fingerprint(subject), 0)

    def bind(self, question):
        tokens = list(TOKEN.finditer(question))
        spans = []
        i = 0
        while i < len(tokens):
            for j in range(min(i+24, len(tokens)), i, -1):
                start, end = tokens[i].start(), tokens[j-1].end()
                text = question[start:end]
                if self.mask(text):
                    spans.append((start, end, text))
                    i = j
                    break
            else:
                i += 1
        masked = question
        for start, end, _ in reversed(spans):
            masked = masked[:start]+"entity"+masked[end:]
        return masked, [s for _,_,s in spans]

    @torch.inference_mode()
    def resolve(self, workspace, question):
        if len(question)>512:
            return None
        # Leave unrelated questions to the ordinary generator even if they
        # mention multiple registered subjects.
        if not re.search(r"\b(atomic|elements?|planets?|exoplanets?|discover\w*|publish\w*|publication|"
                         r"author\w*|writer\w*|same (?:person|individual) write|written|capitals?|"
                         r"melts?|melting|temperature|mass|weight)\b",
                         question, re.I):
            return None
        masked, subjects = self.bind(question)
        if len(subjects) < 2:
            if re.search(r"\b(higher|lower|earlier|later|larger|smaller|greater|difference|gap|same author|"
                         r"alphabetically|sum|more recently|total|add|heavier|lighter)\b", masked, re.I):
                return "Unknown"
            return None
        if len(subjects)!=2:
            return "Unknown"
        probs = self.program(encode([masked], self.coverage.device)).softmax(1)[0]
        best, index = probs.max(0)
        op = OPS[int(index)]
        if float(best)<.75 or not compatible(op, masked):
            return "Unknown"
        if op in ("earlier","later","years"):
            kind = "paper" if "publish" in masked.lower() or "publication" in masked.lower() else "planet"
        elif op == "alphabetical":
            kind = "capital"
        elif op == "same_author":
            kind = "book"
        else:
            kind = "number"
        if not all(self.supports(s, kind) for s in subjects):
            return "Unknown"
        pairs = workspace.factual.answers([PROMPTS[kind].format(s) for s in subjects], workspace.refine)
        return combine(op, subjects, pairs, lambda s: self.symbol(workspace, s))

    def symbol(self, workspace, subject):
        if not self.supports(subject, "symbol"):
            return "Unknown"
        text, score = workspace.factual.answers([PROMPTS["symbol"].format(subject)], workspace.refine)[0]
        return text if score>=.9 and re.fullmatch("[A-Z][a-z]?", text) else "Unknown"


def combine(op, subjects, pairs, symbol):
    if len(pairs)!=2 or any(not text or text=="Unknown" or not score>=.9 for text,score in pairs):
        return "Unknown"
    left, right = [x[0] for x in pairs]
    if op == "same_author":
        return "yes" if left.casefold()==right.casefold() else "no"
    if op == "alphabetical":
        return min(left, right, key=str.casefold)
    if not all(re.fullmatch("[0-9]{1,4}", x) for x in (left, right)):
        return "Unknown"
    a,b = int(left), int(right)
    if op in ("earlier","later","years"):
        if not (1800<=a<=2100 and 1800<=b<=2100):
            return "Unknown"
    elif not (1<=a<=118 and 1<=b<=118):
        return "Unknown"
    if op in ("gap", "years"):
        return str(abs(a-b))
    if op == "sum":
        return str(a+b)
    if op not in ("higher", "lower", "higher_symbol", "lower_symbol", "earlier", "later"):
        return "Unknown"
    if a == b:
        return "Equal"
    high = op in ("higher", "higher_symbol", "later")
    winner = subjects[int((b>a)==high)]
    return symbol(winner) if op.endswith("_symbol") else winner
