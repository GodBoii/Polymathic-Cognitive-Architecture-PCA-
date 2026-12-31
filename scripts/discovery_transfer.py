"""Test live evidence recovery on the 96 article-disjoint prompts and replay exact gains."""
from pathlib import Path
import json

import torch

from model_core.discovery import Discovery,program_answer
from model_core.native_paths import Facts
from model_core.native_policy import route
from model_core.native_votes import choose
from model_core.rediscovery import alternatives
from model_core.retry_policy import recover
from scripts.native_transfer import sample
from train.retry_policy import records


def run(root):
    torch.set_num_threads(2)
    agent = Discovery(root)
    facts = Facts(root)
    try:
        # Select gained answers from cached evaluation, then verify live reproduction.
        for q,truth,trace,branches in records(root/"native","test"):
            old = route(q,facts) or choose(trace,agent.voter,agent.initial)
            if old["answer"] is not None:
                continue
            result = program_answer(q,agent.compiler,agent.facts) or recover(
                trace,agent.voter,agent.net,agent.cutoff,agent.initial,branches.get,alternatives(q,trace))
            if result["answer"] in truth:
                live = agent.answer(q)
                print("gain reproduced",live["answer"]==result["answer"],live["answer"],
                      live.get("source"),flush=True)
        rows = sample(root)
        attempts = hits = retries = 0
        for q,truth in rows:
            result = agent.answer(q)
            attempts += result["answer"] is not None
            hits += result["answer"] in truth
            retries += bool(result.get("recovery",{}).get("attempts"))
        print(json.dumps(dict(n=len(rows),exact=hits,attempts=attempts,retries=retries)))
    finally:
        facts.close()
        agent.close()


if __name__=="__main__":
    run(Path("train/runs"))
