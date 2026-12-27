"""Compare private multitask weights with the saved contrast parent."""
from pathlib import Path
import json
import random

import torch

from data_pipeline.omni_batches import Corpus
from model_core.inference import Session
from scripts.independent_qa import evaluate,sample
from scripts.joint_check import generation,retention
from train.workspace import examples


def check(root):
    fresh = sample(root,fresh=True)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    for name in ("contrast","private"):
        path = root/name/("pca.pt" if name=="private" else "selected.pt")
        with Session(path,device="cuda") as s:
            print(json.dumps(dict(model=name,parameters=sum(p.numel() for p in s.model.parameters()),
                                  retention=retention(s,corpus))),flush=True)
            rows = examples(root,s.sp)[2]
            random.Random(82).shuffle(rows)
            pairs = [(p,q,{a}) for p,q,a in rows]
            negative = [(rows[(i+len(rows)//2)%len(rows)][0],q,set())
                        for i,(_,q,a) in enumerate(rows)
                        if a.casefold() not in rows[(i+len(rows)//2)%len(rows)][0].casefold()]
            for kind,group in (("reading",pairs),("fresh",fresh),("mismatch",negative)):
                report,_ = evaluate(s,group)
                print(json.dumps(dict(model=name,kind=kind,**report)),flush=True)
        del s
        with Session(path,library=root/"library") as s:
            print(json.dumps(dict(model=name,generation=generation(s))),flush=True)
            if name=="private":
                for q in ("What is the birthplace of Gabriela Montero the capital of?",
                          "Who lived longer, Ada Lovelace or Marie Curie?"):
                    print(json.dumps(s.answer(q)),flush=True)
        del s


if __name__=="__main__":
    torch.set_num_threads(2)
    check(Path("train/runs"))
