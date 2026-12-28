"""Train on question-to-support pairs. No label strings enter the query encoder."""
from pathlib import Path
import random
import re
import json

import torch
from torch.nn import functional as F

from data_pipeline.knowledge import split
from model_core.native_search import Retriever,ids,kind


def examples(path):
    for article in json.loads(path.read_text(encoding="utf8"))["data"]:
        if split(article["title"])!=0:
            continue
        for p in article["paragraphs"]:
            text = p["context"]
            for qa in p["qas"]:
                a = qa["answers"][0]
                i = a["answer_start"]
                j = i+len(a["text"])
                lo = max(text.rfind(". ",0,i)+1,i-240,0)
                end = text.find(". ",j)
                hi = min(j+240,end+1 if end>=0 else len(text))
                yield ids(qa["question"],True),ids(text[lo:hi]),kind(a["text"])


def run(root):
    torch.manual_seed(263)
    torch.set_num_threads(2)
    rng = random.Random(263)
    folder = root/"native"
    folder.mkdir(exist_ok=True)
    rows = list(examples(root/"knowledge/squad.json"))
    net = Retriever().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.012)
    for epoch in range(5):
        rng.shuffle(rows)
        hits = count = 0
        for i in range(0,len(rows),192):
            chunk = rows[i:i+192]
            q,d,y = zip(*chunk)
            # Remove a fraction of surface cues to learn related terms.
            q = [[t for t in seq if rng.random()>.2] or seq for seq in q]
            scores,intents = net(q,d)
            target = torch.arange(len(q),device="cuda")
            loss = F.cross_entropy(scores,target)+.4*F.cross_entropy(intents,torch.tensor(y,device="cuda"))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            hits += int((scores.argmax(1)==target).sum())
            count += len(q)
        print(epoch+1,count,hits,flush=True)
    torch.save(net.cpu().state_dict(),folder/"retriever.tmp")
    (folder/"retriever.tmp").replace(folder/"retriever.pt")


if __name__=="__main__":
    run(Path("train/runs"))
