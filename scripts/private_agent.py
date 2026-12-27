"""Local sequence planning and evidence-backed answers with a fixed set of read-only operations."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import torch

from model_core.inference import Session
from model_core.multitask import ACTIONS,BEGIN,FAILED
from scripts.local_planner import inspect,version


@torch.inference_mode()
def next_action(session,task,events):
    if not task.strip() or len(events)>64:
        raise ValueError("Use a task and up to 64 observed events")
    vocab = session.schema["v"]
    terms = set(re.findall("[a-z]+",task.lower()))
    x = torch.tensor([[float(w in terms) for w in vocab]+[float("?" in task)]],device=session.device)
    history = [BEGIN]
    for event in events:
        if event not in ACTIONS[:-1] and event!="failed":
            raise ValueError("Unknown tool event")
        history.append(FAILED if event=="failed" else ACTIONS.index(event))
    logits,_ = session.model.actions(x,torch.tensor([history],device=session.device))
    probs = logits[0,-1].softmax(0)
    return dict(zip(ACTIONS,[round(float(s),5) for s in probs]))


def workspace(session,task,root,events=(),execute=False):
    report = dict(predictions=next_action(session,task,events),observations={},failures={},answer=None)
    if not execute:
        return report
    words = set(re.findall("[a-z]+",task.lower()))
    permitted = {"inspect":(inspect,{"workspace","files","tests","modules","project","model"}),
                 "version":(version,{"git","status","repository","changes"})}
    history = list(events)
    # The task authorizes the operations. The learned policy orders them.
    options = {name for name,(_,scope) in permitted.items() if words & scope}
    while options and len(history)<64:
        probabilities = next_action(session,task,history)
        operation = max(sorted(options),key=probabilities.get)
        options.remove(operation)
        try:
            report["observations"][operation] = permitted[operation][0](root)
        except (OSError,subprocess.SubprocessError) as exc:
            report["failures"][operation] = type(exc).__name__
            history.append("failed")
        else:
            history.append(operation)
    report["answer"] = " ".join(report["observations"].values()) or None
    report["after"] = next_action(session,task,history)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--observed",nargs="*",default=[])
    parser.add_argument("--read-only",action="store_true")
    parser.add_argument("--bundle",type=Path,default=Path("train/runs/private/pca.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with Session(args.bundle) as session:
        print(json.dumps(workspace(session,args.task,Path.cwd(),args.observed,args.read_only)))
