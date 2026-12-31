"""Predict missing evidence and expected search gains from observations available now."""
import torch
from torch import nn

from model_core.native_votes import choose
from model_core.rediscovery import ACTIONS,merge


def signals(trace,voter):
    result = choose(trace,voter,0.)
    search = result["search"]
    docs = trace["docs"]
    anchors = trace["anchors"]
    missing = [a for a in anchors if not any(a in d["context"].casefold() for d in docs)]
    strongest = sorted([s["features"][0] for s in trace["spans"]],reverse=True)+[0.,0.]
    values = [min(len(anchors),10)/10,len(missing)/max(1,len(anchors)),len(docs)/16,
              min(search["candidates"],40)/40,search.get("score",0.),search.get("null",1.),
              strongest[0],strongest[0]-strongest[1],int(bool(trace["cues"])),
              max((d["coverage"] for d in docs),default=0.),
              max((d["semantic"] for d in docs),default=0.),
              max((d["cue"] for d in docs),default=0.),
              *[int(trace["role"]==r) for r in ("author","performer","singer","place","release","winner")]]
    return torch.tensor(values,dtype=torch.float32),missing


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(18,16),nn.Tanh(),nn.Dropout(.15),nn.Linear(16,4))

    def forward(self,x):
        return self.head(x)


def restore(folder):
    state = torch.load(folder/"retry.pt",map_location="cpu",weights_only=True)
    model = Controller().eval()
    model.load_state_dict(state["weights"])
    return model,state["threshold"]


@torch.inference_mode()
def recover(trace,voter,controller,cutoff,initial,fetch,available):
    base = choose(trace,voter,initial)
    if base["answer"] is not None:
        return base
    x,missing = signals(trace,voter)
    p = controller(x).sigmoid().tolist()
    order = sorted(range(len(ACTIONS)),key=lambda i:-p[i+1])
    log = dict(missing_terms=missing,missing_estimate=p[0],
               predicted_gain=dict(zip(ACTIONS,p[1:])),attempts=[])
    current = trace
    # A retry cannot replace an existing answer. Recheck after each operation.
    for i in order:
        action = ACTIONS[i]
        if not available[action] or len(log["attempts"])>=2:
            continue
        if p[0]<.35 or (log["attempts"] and p[i+1]<.025):
            break
        extra = fetch(action)
        previous = len(current["docs"])
        current = merge(current,extra)
        added = len(current["docs"])-previous
        log["attempts"].append(dict(action=action,added=added))
        if not added:
            continue
        decision = choose(current,voter,cutoff)
        if decision["answer"] is not None:
            return dict(decision,recovery=log)
    return dict(base,recovery=log)
