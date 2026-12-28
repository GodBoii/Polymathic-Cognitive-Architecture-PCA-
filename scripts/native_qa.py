"""Offline PCA QA. No automatic downloads, external experts or hidden question lookups."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.native_reader import Native,literal
from model_core.native_paths import Facts
from model_core.native_policy import decide,load_policy,route
from model_core.native_votes import choose,restore
from train.native_policy import load


def answer(q,native,facts,policy,select=choose):
    if not q.strip() or len(q)>400:
        raise ValueError("Expected 1 to 400 characters")
    result = route(q,facts)
    if result is not None:
        return result
    trace = native.trace(q)
    result = select(trace,*policy)
    if result["answer"] is not None:
        a,b = result["article_span"]
        article = next(d for d in trace["docs"] if d["source"]==result["source"]
                       and d["context"]==result["context"])
        title,body,url = native.sections.article(article["doc"])
        if url!=result["source"] or body[a:b]!=result["answer"]:
            raise ValueError("Source verification failed")
    return result


def audit(rows,facts,policy,select=choose):
    stats = Counter()
    for q,answers,trace in rows:
        stats["n"] += 1
        for name,predicate in (
            ("lexical",lambda d:d["lexical"]),
            ("hybrid",lambda d:d["semantic_top"]),
            ("first",lambda d:d["semantic_top"] and d["step"]==0),
            ("opening",lambda d:d["semantic_top"] and d["start"]==0)):
            stats[name+"_contains"] += any(predicate(d) and any(literal(d["context"],a) for a in answers)
                                          for d in trace["docs"])
        initial = select(trace,*policy)
        structured = route(q,facts)
        result = structured or initial
        stats["structured_hits"] += structured is not None and result["answer"] in answers
        stats["structured_attempts"] += structured is not None and result["answer"] is not None
        stats["gained"] += result["answer"] in answers and initial["answer"] not in answers
        stats["lost"] += result["answer"] not in answers and initial["answer"] in answers
        stats["exact"] += result["answer"] in answers
        stats["attempts"] += result["answer"] is not None
        stats[result["reason"]] += 1
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question",nargs="?")
    parser.add_argument("--audit",action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first-policy",action="store_true")
    group.add_argument("--wider",action="store_true")
    args = parser.parse_args()
    if bool(args.question)==args.audit:
        parser.error("Choose one question or --audit")
    root = Path("train/runs")
    torch.set_num_threads(2)
    select,loader = (decide,load_policy) if args.first_policy else (choose,restore)
    policy = loader(root/"native")
    if args.wider:
        budget = json.loads((root/"native/budget.json").read_text(encoding="utf8"))
        policy = policy[0],budget["threshold"]
    facts = Facts(root)
    try:
        if args.audit:
            for part in ("test","transfer"):
                print(part,json.dumps(audit(load(root/"native",part),facts,policy,select)))
        else:
            reader = Native(root,"cuda" if torch.cuda.is_available() else "cpu")
            try:
                print(json.dumps(answer(args.question,reader,facts,policy,select),indent=2))
            finally:
                reader.close()
    finally:
        facts.close()
