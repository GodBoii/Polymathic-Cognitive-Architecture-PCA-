"""Native role prediction, mention extraction and conditional search text generation."""
from collections import Counter
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.relation_windows import find_mentions
from data_pipeline.typed_facts import KINDS,key
from model_core.native_search import token


FIELDS = ["unknown"]+sorted(KINDS)
WORDS = re.compile(r"\w+")


def encode(text):
    return [1+token(w.casefold())%16384 for w in WORDS.findall(text)] or [1]


def window(text,lo,hi):
    if not 0<=lo<hi<=len(text):
        raise ValueError("Invalid mention boundary")
    return encode(text[max(0,lo-150):lo])[-14:]+[16386]+encode(text[hi:hi+90])[:8]


def padded(rows,device):
    return pad_sequence([torch.tensor(r) for r in rows],batch_first=True).to(device)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16387,48,padding_idx=0)
        self.encoder = nn.GRU(48,48,batch_first=True,bidirectional=True)
        self.drop = nn.Dropout(.22)
        self.role = nn.Linear(96,len(FIELDS))
        self.subject = nn.Linear(96,1)

    def forward(self,x):
        seq = nn.utils.rnn.pack_padded_sequence(self.drop(self.embedding(x)),x.ne(0).sum(1).cpu(),
                                                batch_first=True,enforce_sorted=False)
        y,h = self.encoder(seq)
        states = nn.utils.rnn.pad_packed_sequence(y,batch_first=True)[0]
        tags = self.subject(states).squeeze(-1)
        return self.role(self.drop(torch.cat([h[0],h[1]],1))),tags

    @classmethod
    def restore(cls,path):
        model = cls()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        return model.eval()


class Language:
    def __init__(self,folder):
        self.questions = Encoder.restore(folder/"question_role.pt")
        self.clauses = Encoder.restore(folder/"clause_role.pt")
        self.lexicon = torch.load(folder/"translations.pt",weights_only=True)

    @torch.inference_mode()
    def interpret(self,q):
        words = WORDS.findall(q.lower())
        if not 1<=len(words)<=48:
            raise ValueError("Expected 1-48 question words")
        logits,tags = self.questions(padded([encode(q)],"cpu"))
        p = logits[0].softmax(0)
        score,k = p.max(0)
        selected = [w for w,v in zip(words,tags[0].sigmoid().tolist()) if v>=.5]
        expansion = Counter()
        for word in set(words)-set(selected):
            expansion.update(self.lexicon.get(word,{}))
        novel = [w for w,_ in sorted(expansion.items(),key=lambda x:(-x[1],x[0])) if w not in words][:3]
        return dict(subject=" ".join(selected),field=FIELDS[int(k)],confidence=float(score),
                    generated=novel,distribution=p.tolist())

    @torch.inference_mode()
    def extract(self,text):
        spans = list(find_mentions(text))[:64]
        if not spans:
            return []
        logits,_ = self.clauses(padded([window(text,a,b) for a,b in spans],"cpu"))
        results = []
        for (a,b),p in zip(spans,logits.softmax(1)):
            score,k = p.max(0)
            if k and score>=.5:
                results.append(dict(value=text[a:b],field=FIELDS[int(k)],confidence=float(score),span=[a,b]))
        return results
