"""Article-held-out retrieval with all paragraphs from up to eight articles per candidate group."""
from pathlib import Path
import json
import random

import torch

from data_pipeline.knowledge import split
from model_core.native_search import Retriever,ids,kind
from model_core.library import terms


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    net = Retriever().eval()
    net.load_state_dict(torch.load(root/"native/retriever.pt",weights_only=True))
    articles = json.loads((root/"knowledge/squad.json").read_text(encoding="utf8"))["data"]
    rng = random.Random(915)
    groups = [a for a in articles if split(a["title"])==2]
    rng.shuffle(groups)
    n = intent = 0
    totals = torch.zeros(3,2,dtype=torch.long)
    for start in range(0,len(groups),8):
        docs,queries,labels,forms = [],[],[],[]
        for a in groups[start:start+8]:
            for p in a["paragraphs"]:
                if not p["qas"]:
                    continue
                qa = rng.choice(p["qas"])
                docs.append(p["context"])
                queries.append(qa["question"])
                labels.append(len(docs)-1)
                forms.append(kind(qa["answers"][0]["text"]))
        if len(docs)<5:
            continue
        sim,pred = net([ids(q,True) for q in queries],[ids(d) for d in docs])
        qsets = [set(terms(q)) for q in queries]
        dsets = [set(terms(d)) for d in docs]
        lexical = torch.tensor([[len(q&d)/max(1,len(q)) for d in dsets] for q in qsets])
        gold = torch.tensor(labels)
        for row,scores in enumerate((lexical,sim,lexical+.8*sim/16)):
            top = scores.argsort(dim=1,descending=True,stable=True)[:,:5]
            totals[row,0] += (top[:,0]==gold).sum()
            totals[row,1] += (top==gold[:,None]).any(1).sum()
        n += len(queries)
        intent += int((pred.argmax(1)==torch.tensor(forms)).sum())
    print(n,intent,totals.tolist())


if __name__=="__main__":
    run(Path("train/runs"))
