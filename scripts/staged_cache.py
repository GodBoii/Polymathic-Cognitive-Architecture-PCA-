"""Build prefix-only decisions before computing the training labels for future utility."""
from pathlib import Path

import torch

from model_core.staged import expanded,initial


def replay(sample,state):
    q,a,_,_,_,items = sample
    first = [r for r in items if "mention" not in r["doc"] and not r["doc"].get("recheck")]
    base = [r for r in items if not r["doc"].get("recheck")]
    more = [r for r in items if r["doc"].get("recheck")]
    steps = [initial(q,group,state["competition"],state["abstain"]) for group in (first,base)]
    steps.append(expanded(q,base,more,state))
    answers = [step.verdict.render()["answer"] for step in steps]
    targets = [int(v==a) if v else -1 for v in answers]
    # Weak labels for stage-specific operations. Later sources are excluded from earlier inputs.
    support = any(a in r["doc"]["context"] for r in first)
    available = any(r["answer"]==a and r["allowed"] for r in base)
    verified = any(r["answer"]==a and r["allowed"] for r in more)
    return torch.stack([s.features for s in steps]),targets,[support,available,verified],len(more)


def build(folder):
    torch.set_num_threads(2)
    state = torch.load(folder/"loop.pt",weights_only=True,map_location="cpu",mmap=True)
    for part in (1,0,2):
        samples = torch.load(folder/f"arbitration{part}.pt",weights_only=True)
        features,outcomes,tasks,extra = zip(*(replay(r,state) for r in samples))
        data = dict(x=torch.stack(features),y=torch.tensor(outcomes),
                    tasks=torch.tensor(tasks),extra=torch.tensor(extra))
        path = folder/f"stage{part}.pt"
        torch.save(data,path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(part,len(samples),data["y"].eq(1).sum(0).tolist(),flush=True)


if __name__=="__main__":
    build(Path("train/runs/private"))
