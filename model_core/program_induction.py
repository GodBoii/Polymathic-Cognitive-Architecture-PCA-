"""Induce an ordered list of typed operations from a nested noun phrase."""
import re

import torch
from torch import nn

from model_core.native_paths import Plan


def tokens(text):
    return re.findall(r"[\w]+",text.casefold())


class Compiler(nn.Module):
    def __init__(self,vocab,fields):
        super().__init__()
        self.vocab = vocab
        self.fields = fields
        self.embed = nn.Embedding(len(vocab)+2,40,padding_idx=0)
        self.context = nn.GRU(40,48,batch_first=True,bidirectional=True)
        self.tag = nn.Linear(96,len(fields)+1)

    def encode(self,words):
        return [self.vocab.get(w,1) for w in words]

    def forward(self,x):
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(x),x.ne(0).sum(1).cpu(),
                                                    batch_first=True,enforce_sorted=False)
        encoded = self.context(packed)[0]
        return self.tag(nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True)[0])

    @torch.inference_mode()
    def compile(self,q):
        # The final entity is opaque to the model. Quotes disambiguate names containing 'of'.
        text = q.strip().rstrip("?.").strip()
        if not text or len(text)>400:
            return None
        quoted = re.fullmatch(r'(.+?\bof)\s+"([^"]+)"',text,re.I)
        if quoted:
            prefix,subject = quoted.groups()
        else:
            positions = list(re.finditer(r"\bof\s+",text,re.I))
            if not positions:
                return None
            prefix,subject = text[:positions[-1].end()],text[positions[-1].end():]
        seq = tokens(prefix)+["entity"]
        blocked = {"not","never","except","current","now","latest","or","and","today","currently"}
        if not subject.strip() or len(seq)>48 or blocked.intersection(tokens(text)):
            return None
        if any(w not in self.vocab for w in seq):
            return None
        x = torch.tensor([self.encode(seq)],device=self.embed.weight.device)
        scores,tags = self(x)[0].softmax(1).max(1)
        path = [self.fields[t-1] for t in tags.tolist() if t]
        if not 1<=len(path)<=4 or len(path)!=seq.count("of") or float(scores.min())<.80:
            return None
        return Plan(subject.strip(),tuple(reversed(path)))

    @classmethod
    def restore(cls,path):
        state = torch.load(path,weights_only=True,map_location="cpu")
        net = cls(state["vocab"],state["fields"])
        net.load_state_dict(state["weights"])
        return net.eval()
