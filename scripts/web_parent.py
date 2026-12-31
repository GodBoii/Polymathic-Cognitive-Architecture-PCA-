"""Freeze native parent decisions and all retrievable evidence before scoring."""
from pathlib import Path
import json

import torch

from model_core.discovery import Discovery,program_answer
from model_core.rediscovery import ACTIONS,alternatives,merge
from model_core.retry_policy import recover


def trace_question(agent,q):
    structured = program_answer(q,agent.compiler,agent.facts)
    trace = agent.native.trace(q)
    queries = alternatives(q,trace)
    extra = {a:agent.engine.collect(agent.native,q,trace,a,queries[a]) for a in ACTIONS}
    result = structured or recover(trace,agent.voter,agent.net,agent.cutoff,agent.initial,extra.get,queries)
    for a in ACTIONS:
        trace = merge(trace,extra[a])
    return result,trace


def run(root):
    torch.set_num_threads(2)
    agent = Discovery(root)
    try:
        for name in ("blind","check"):
            folder = root/"native"
            path = folder/f"parent-{name}.jsonl"
            rows = json.loads((folder/f"web-{name}.json").read_text(encoding="utf8"))
            with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
                for i,(q,_,_) in enumerate(rows,1):
                    print(json.dumps([q,*trace_question(agent,q)]),file=out)
                    if i%50==0:
                        print(name,i,flush=True)
            path.with_suffix(".tmp").replace(path)
    finally:
        agent.close()


if __name__=="__main__":
    run(Path("train/runs"))
