"""Obtain parent predictions and native evidence. Never pass references to search."""
from pathlib import Path
import json
import hashlib

import torch

from model_core.verified_discovery import Verified,candidates,decide
from model_core.query_synthesis import expand
from scripts.web_parent import trace_question


def run(root):
    torch.set_num_threads(2)
    folder = root/"meaning"
    raw = (folder/"reserved.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!="b36ed56d0543debef1956686443caa4492219b30a4fa0576d1196a614a683039":
        raise ValueError("Reserved questions changed")
    parent = Verified(root)
    settings = json.loads((root/"native/proof-settings.json").read_text())
    path = folder/"reserved-traces.jsonl"
    try:
        with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
            for i,(q,_,_) in enumerate(json.loads(raw),1):
                base,trace = trace_question(parent.agent,q)
                intent = parent.language.interpret(q)
                trace,_ = expand(parent.agent,q,trace,intent)
                choice = candidates(parent.model,parent.language,parent.agent.facts,q,base,trace,intent)
                print(json.dumps([q,decide(choice,**settings),trace]),file=out)
                if i%32==0:
                    print("stored",i,flush=True)
        path.with_suffix(".tmp").replace(path)
    finally:
        parent.close()


if __name__=="__main__":
    run(Path("train/runs"))
