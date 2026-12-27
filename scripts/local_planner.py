"""Local Codex-derived action preferences. Only fixed read-only operations are executable."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import torch


def suggest(task,artifact):
    if not task.strip():
        raise ValueError("Empty task")
    schema = artifact["schema"]
    vocab = schema["v"]
    actions = schema["actions"]
    terms = set(re.findall("[a-z]+",task.lower()))
    x = torch.tensor([int(w in terms) for w in vocab]+[int("?" in task)],dtype=torch.float32)
    prior = artifact["prior"]
    predicted = .5*(artifact["weight"]@x+prior.logit()).sigmoid()+.5*prior
    tools = dict(zip(actions,predicted[:len(actions)].tolist(),strict=True))
    response = predicted[len(actions):]-prior[len(actions):]
    suggestions = [vocab[i] for i in response.topk(min(len(vocab),6)).indices if response[i]>.04]
    return dict(tools={k:round(v,3) for k,v in tools.items() if k!="other"},answer_topics=suggestions)


def inspect(root):
    tests = len(list((root/"tests").glob("test_*.py")))
    models = len(list((root/"model_core").glob("*.py")))
    return f"The workspace contains {tests} test modules and {models} Python files in model_core."


def version(root):
    result = subprocess.run(["git","--no-optional-locks","status","--porcelain","--untracked-files=normal"],
                            cwd=root,timeout=15,check=True,capture_output=True)
    return f"Git reports {len(result.stdout.splitlines())} changed or untracked entries."


def run(task,root,execute=False):
    artifact = torch.load(root/"train/runs/private/planner.pt",map_location="cpu",weights_only=True)
    report = suggest(task,artifact)
    report["observations"] = {}
    if execute:
        names = set(re.findall("[a-z]+",task.lower()))
        supported = {"inspect":(inspect,{"workspace","repo","files","project","tests","model"}),
                     "version":(version,{"git","changes","status","repository","repo"})}
        for key,(operation,scope) in supported.items():
            if report["tools"].get(key,0)>=.5 and names&scope:
                report["observations"][key] = operation(root)
    report["answer"] = " ".join(report["observations"].values()) or None
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--read-only",action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.task,Path.cwd(),args.read_only)))
