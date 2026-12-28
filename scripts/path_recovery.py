"""Measure which missing chains can be recovered with a broader second expansion."""
from collections import Counter
import json
from pathlib import Path

import torch

from data_pipeline.natural_programs import load,tokens
from model_core.free_program import FreeProgram,proposals


def check(root,part):
    folder = root/"library"
    parser = FreeProgram(folder,torch.load(root/"private/free_program.pt",weights_only=True))
    counts = Counter()
    try:
        for question,title,masked,path in load(folder,part):
            if len(path)!=2:
                continue
            counts["two"] += 1
            options = proposals(parser.db,question,parser.lexicon,parser.phrases)
            counts["title"] += any(tokens(n)==tokens(title) for n,*_ in options)
            counts["first_edge"] += any(tokens(n)==tokens(title) and p[0]==path[0] for n,p,*_ in options)
            counts["reachable"] += any(tokens(n)==tokens(title) and p==path for n,p,*_ in options)
            guess = parser.predict(question)
            if guess:
                counts["won"] += guess[1]==path and tokens(guess[0])==tokens(title)
            extra = proposals(parser.db,question,parser.lexicon,parser.phrases,explore=True)
            counts["explored"] += any(tokens(n)==tokens(title) and p==path for n,p,*_ in extra)
            second = parser.predict(question,explore=True)
            if second:
                counts["second_won"] += second[1]==path and tokens(second[0])==tokens(title)
                counts["second_accepted"] += bool(parser.plan(question,explore=True))
                counts["second_correct"] += bool(parser.plan(question,explore=True)) and second[1]==path and tokens(second[0])==tokens(title)
        return counts
    finally:
        parser.close()


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    for p in ("train","test"):
        print(json.dumps({p:check(root,p)}),flush=True)
