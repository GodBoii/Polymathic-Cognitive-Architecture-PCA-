"""Run one local question or compare the native parent with learned search retries."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.discovery import Discovery,program_answer
from model_core.native_paths import Facts
from model_core.native_policy import route
from model_core.native_votes import choose
from model_core.rediscovery import ACTIONS,alternatives,merge
from model_core.retry_policy import recover
from train.retry_policy import records,present,training


def evaluate(agent,root,part):
    folder = root/"native"
    data = list(records(folder,part))
    x,y = training(data,agent.voter)
    probs = agent.net(x).detach().sigmoid()
    prior = torch.load(folder/"retry.pt",weights_only=True)["prior"]
    print(part,"missing",int(y[:,0].sum()),"Brier learned/prior",
          float((probs[:,0]-y[:,0]).square().mean()),float((prior-y[:,0]).square().mean()),flush=True)
    stats = Counter()
    facts = Facts(root)
    try:
        for q,truth,trace,branches in data:
            original = route(q,facts) or choose(trace,agent.voter,agent.initial)
            result = program_answer(q,agent.compiler,agent.facts)
            available = alternatives(q,trace)
            if result is None:
                result = recover(trace,agent.voter,agent.net,agent.cutoff,agent.initial,branches.get,available)
            steps = result.get("recovery",{}).get("attempts",[])
            if steps:
                stats["retried"] += 1
                stats["first_"+steps[0]["action"]] += 1
                fresh = not present(trace,truth)
                first = branches[steps[0]["action"]]
                stats["first_new"] += fresh and present(first,truth)
                stats["any_new"] += fresh and any(present(branches[s["action"]],truth) for s in steps)
                stats["possible_new"] += fresh and any(present(branches[a],truth) for a in ACTIONS)
                stats["operations"] += len(steps)
                stats["added"] += sum(s["added"] for s in steps)
                for a in ACTIONS:
                    stats["new_"+a] += fresh and present(branches[a],truth)
                    single = choose(merge(trace,branches[a]),agent.voter,agent.cutoff) if branches[a]["docs"] else {}
                    stats[a+"_fixed_hit"] += single.get("answer") in truth
                    stats[a+"_fixed_attempt"] += single.get("answer") is not None
            if "article_span" in result:
                lo,hi = result["article_span"]
                docs = trace["docs"]+[d for b in branches.values() for d in b["docs"]]
                if not any(d["source"]==result["source"] and lo>=d["start"] and
                           d["context"][lo-d["start"]:hi-d["start"]]==result["answer"] for d in docs):
                    raise ValueError("Broken provenance")
            old,new = original["answer"],result["answer"]
            stats["n"] += 1
            stats["old_attempts"] += old is not None
            stats["old_hits"] += old in truth
            stats["attempts"] += new is not None
            stats["hits"] += new in truth
            stats["lost"] += old in truth and new not in truth
            stats["gained"] += old not in truth and new in truth
            stats["compiled"] += "program" in result
        print(part,json.dumps(stats),flush=True)
    finally:
        facts.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question",nargs="?")
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    if bool(args.question)==args.audit:
        parser.error("Supply one question or --audit")
    torch.set_num_threads(2)
    root = Path("train/runs")
    agent = Discovery(root)
    try:
        if args.audit:
            for part in ("dev","test","transfer"):
                evaluate(agent,root,part)
        else:
            print(json.dumps(agent.answer(args.question),indent=2))
    finally:
        agent.close()
