"""Score a supplied claim or run local question answering with the semantic reviewer."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.meaning_pairs import encode
from model_core.meaning_qa import inspect,restore,select
from model_core.query_synthesis import expand
from model_core.verified_discovery import Verified,candidates,decide
from scripts.meaning_benchmark import digest
from scripts.web_parent import trace_question
from train.semantic_loop import support


@torch.inference_mode()
def check(model,claim,text,threshold):
    if not claim.strip() or not text.strip():
        raise ValueError("Nonempty claim and evidence required")
    from data_pipeline.meaning_pairs import TOKEN
    if len(TOKEN.findall(claim))>32 or len(TOKEN.findall(text))>64:
        raise ValueError("Use a claim of up to 32 tokens and one evidence passage of up to 64 tokens")
    x = torch.tensor([encode(claim,text)],device=next(model.parameters()).device)
    rank,logits = model(x)
    score = float(support(rank,logits)[0])
    return dict(supported=score>=threshold,support_score=score,threshold=threshold,
                warning="Experimental evidence score. This does not establish factual truth.")


def answer(root,net,q,settings):
    if not q.strip() or len(q)>400:
        raise ValueError("Expected a short nonempty question")
    parent = Verified(root)
    try:
        base,trace = trace_question(parent.agent,q)
        intent = parent.language.interpret(q)
        trace,_ = expand(parent.agent,q,trace,intent)
        options = candidates(parent.model,parent.language,parent.agent.facts,q,base,trace,intent)
        previous = decide(options,**json.loads((root/"native/proof-settings.json").read_text()))
        return select(previous,inspect(net,q,trace),**settings)
    finally:
        parent.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--question")
    mode.add_argument("--claim")
    parser.add_argument("--evidence")
    parser.add_argument("--events",choices=["adapted","varied","grammar","grammar5m"],help="Experimental controlled event probes only")
    args = parser.parse_args()
    if args.events and not args.claim:
        parser.error("--events requires --claim and --evidence")
    if bool(args.claim)!=bool(args.evidence):
        parser.error("Use --claim with --evidence, or --question alone")
    torch.set_num_threads(2)
    root = Path("train/runs")
    folder = root/"meaning"
    settings = json.loads((folder/"frozen.json").read_text())
    if digest(folder/"meaning.pt")!=settings["weights"]:
        raise ValueError("Unexpected semantic checkpoint")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.events:
        from model_core.event_bridge import bind,restore_event
        checkpoint = "events.pt" if args.events == "adapted" else args.events + ".pt"
        net = restore_event(folder,device,checkpoint)
        args.claim,args.evidence = bind(args.claim,args.evidence)
    else:
        net = restore(folder,device)
    result = (check(net,args.claim,args.evidence,settings["nli"]) if args.claim else
              answer(root,net,args.question,settings["qa"]))
    print(json.dumps(result,indent=2))
