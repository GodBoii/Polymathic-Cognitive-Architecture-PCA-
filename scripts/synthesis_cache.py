"""Run learned searches before verification. No reference text enters the retriever."""
from pathlib import Path
import json

import torch

from model_core.claim_encoder import Language
from model_core.discovery import Discovery,program_answer
from model_core.native_votes import choose
from model_core.query_synthesis import expand
from model_core.rediscovery import ACTIONS,alternatives,merge
from model_core.retry_policy import recover
from train.retry_policy import records


def traces(agent,folder,part):
    if part in ("blind","check"):
        with (folder/f"parent-{part}.jsonl").open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    else:
        for q,_,trace,extra in records(folder,part):
            base = program_answer(q,agent.compiler,agent.facts) or recover(
                trace,agent.voter,agent.net,agent.cutoff,agent.initial,extra.get,alternatives(q,trace))
            for a in ACTIONS:
                trace = merge(trace,extra[a])
            yield q,base,trace


def run(root):
    torch.set_num_threads(2)
    agent = Discovery(root)
    folder = root/"native"
    language = Language(folder)
    try:
        for part in ("dev","check","test","blind","transfer"):
            path = folder/f"synthesis-{part}.jsonl"
            with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
                for i,(q,base,trace) in enumerate(traces(agent,folder,part),1):
                    intent = language.interpret(q)
                    revised,clauses = expand(agent,q,trace,intent)
                    print(json.dumps([q,base,revised,intent,clauses]),file=out)
                    if i%150==0:
                        print(part,i,flush=True)
            path.with_suffix(".tmp").replace(path)
            print(part,"done",flush=True)
    finally:
        agent.close()


if __name__=="__main__":
    run(Path("train/runs"))
