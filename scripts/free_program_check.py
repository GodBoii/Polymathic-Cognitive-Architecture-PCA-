"""Predict from natural questions before inspecting their annotated entity and path."""
from collections import Counter
import json
from pathlib import Path
import torch

from data_pipeline.natural_programs import load,tokens
from data_pipeline.typed_facts import KINDS
from model_core.free_program import FreeProgram,proposals,execute


def check(root):
    folder = root/"library"
    parser = FreeProgram(folder,torch.load(root/"private/free_program.pt",weights_only=True))
    train = list(load(folder,"train"))
    seen = {tuple(r[2]) for r in train}
    paths = {r[3] for r in train}
    totals = Counter()
    try:
        for q,title,words,target in load(folder,"test"):
            predicted = parser.predict(q)
            totals["n"] += 1
            def correct(name,path):
                return tokens(name)==tokens(title) and path==target
            totals["reachable"] += any(correct(n,p) for n,p,_,_ in proposals(parser.db,q,parser.lexicon,parser.phrases))
            if not predicted:
                continue
            n,p,links,score = predicted
            match = correct(n,p)
            totals["top"] += match
            if score<parser.threshold or not parser.plan(q):
                continue
            totals["accepted"] += 1
            totals["matched"] += match
            totals["new_wording"] += tuple(words) not in seen
            totals["new_wording_matched"] += match and tuple(words) not in seen
            totals["new_path_matched"] += match and target not in paths
            totals["two_hop_matched"] += match and len(p)==2
            totals["outside_old_index"] += match and any(k.lstrip("^") not in KINDS for k in p)
            result = execute(p,links,score)
            totals["single_endpoint"] += bool(result.bounds)
            totals["single_endpoint_correct_path"] += match and bool(result.bounds)
        print(json.dumps(totals),flush=True)
        for q in ("Who handled the cinematography for Inception?",
                  "Which awards did the director of Inception receive?",
                  "Which company distributed Inception?",
                  "What genre would you put Inception in?"):
            result = parser.plan(q)
            print(json.dumps([q,result.render() if result else None]))
    finally:
        parser.close()


if __name__=="__main__":
    torch.set_num_threads(2)
    check(Path("train/runs"))
