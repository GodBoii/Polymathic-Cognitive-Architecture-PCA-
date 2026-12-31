"""Withhold complete relation pairs, not just entity names, from compiler training."""
from pathlib import Path
from itertools import product
import random
import json

import torch
from torch.nn.utils.rnn import pad_sequence

from model_core.program_induction import Compiler,tokens

SURFACES = {
    "director":["director","film director"],
    "author":["author","book author"],
    "producer":["producer","film producer"],
    "musicComposer":["composer","music composer"],
    "creator":["creator","original creator"],
    "founder":["founder","company founder"],
    "birthPlace":["birthplace","birth place"],
    "deathPlace":["deathplace","death place"],
    "birthYear":["birth year","year born"],
    "deathYear":["death year","year deceased"],
    "country":["country","home country"],
    "capital":["capital","capital city"],
    "spouse":["spouse","marriage partner"],
    "occupation":["occupation","profession"],
    "headquarters":["headquarters","head office"],
    "nationality":["nationality","national identity"],
    "parent":["parent","biological parent"],
    "releaseYear":["release year","year released"],
}
FIELDS = list(SURFACES)
PREFIXES = ["what is the","who was the","find the","give me the","what was the","who is the"]
RESERVED = {("director","birthYear"),("director","birthPlace"),("author","nationality"),
            ("musicComposer","birthPlace"),("birthPlace","country"),("country","capital"),
            ("spouse","occupation"),("founder","birthPlace")}


def withheld(path):
    return any(pair in RESERVED for pair in zip(path,path[1:]))


def sample(path,rng):
    words = tokens(rng.choice(PREFIXES))
    labels = [0]*len(words)
    for i,field in enumerate(reversed(path)):
        segment = tokens(rng.choice(SURFACES[field]))
        words.extend(segment+["of"])
        labels.extend([0]*(len(segment)-1)+[FIELDS.index(field)+1,0])
        if i+1<len(path) and rng.random()<.85:
            words.append("the")
            labels.append(0)
    return words+["entity"],labels+[0]


def run(folder):
    torch.manual_seed(194)
    torch.set_num_threads(2)
    rng = random.Random(194)
    paths = [p for n in (1,2) for p in product(FIELDS,repeat=n) if not withheld(p)]
    rows = [sample(p,rng) for p in paths for _ in range(12)]
    vocab = {w:i+2 for i,w in enumerate(sorted({w for seq,_ in rows for w in seq}))}
    net = Compiler(vocab,FIELDS).cuda()
    x = pad_sequence([torch.tensor(net.encode(q)) for q,_ in rows],batch_first=True).cuda()
    y = pad_sequence([torch.tensor(v) for _,v in rows],batch_first=True,padding_value=-1).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.006)
    for epoch in range(6):
        for ix in torch.randperm(len(x)).split(96):
            logits = net(x[ix])
            loss = torch.nn.functional.cross_entropy(logits.transpose(1,2),y[ix,:logits.size(1)],ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    net.cpu().eval()
    torch.save(dict(vocab=vocab,fields=FIELDS,weights=net.state_dict()),folder/"compiler.tmp")
    (folder/"compiler.tmp").replace(folder/"compiler.pt")
    print("rows",len(rows),"training paths",len(paths))
    for n in (2,3,4):
        trials = set()
        while len(trials)<(len(RESERVED) if n==2 else 256):
            path = tuple(rng.choices(FIELDS,k=n))
            if withheld(path):
                trials.add(path)
        correct = accepted = 0
        for path in sorted(trials):
            seq,_ = sample(path,rng)
            result = net.compile(" ".join(seq[:-1]+["Orchid"]))
            accepted += result is not None
            correct += result is not None and result.steps==path
        print(json.dumps(dict(depth=n,paths=len(trials),accepted=accepted,correct=correct)))


if __name__=="__main__":
    run(Path("train/runs/native"))
