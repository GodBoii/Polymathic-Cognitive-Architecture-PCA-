"""Shared text embeddings for native question retrieval and answer-type prediction."""
import re
import zlib
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from model_core.library import terms


@lru_cache(maxsize=65536)
def token(word):
    return 1+zlib.crc32(word.encode("utf8"))%65536


def ids(text,query=False):
    words = terms(text)[:80]
    if query:
        words += ["?"+w for w in re.findall(r"\w+",text.lower())[:2]]
    return [token(w) for w in words] or [0]


def kind(value):
    if re.fullmatch(r"\d{4}",value):
        return 0
    if any(c.isdigit() for c in value):
        return 1
    if value.istitle():
        return 2
    if value[:1].isupper():
        return 3
    return 4


class Retriever(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(65537,96,mode="sum",padding_idx=0)
        self.intent = nn.Linear(96,5)
        self.rewrite = nn.Linear(96,96,bias=False)
        nn.init.eye_(self.rewrite.weight)

    def encode(self,bags,query=False):
        device = self.emb.weight.device
        offsets = [0]
        flat = []
        for bag in bags:
            flat.extend(bag)
            offsets.append(len(flat))
        z = self.emb(torch.tensor(flat,device=device),torch.tensor(offsets[:-1],device=device))
        return F.normalize(self.rewrite(z) if query else z,dim=1)

    def forward(self,q,docs):
        query = self.encode(q,True)
        return 16*query@self.encode(docs).T, self.intent(query*8)
