"""Answer-versus-abstain policy over executable retrieval and span decisions."""
import re
import torch
from torch import nn

from model_core.native_reader import choices
from model_core.native_paths import plan


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.proposal = nn.Sequential(nn.Linear(14,24),nn.Tanh(),nn.Linear(24,1))
        self.missing = nn.Linear(4,1)

    def forward(self,x,valid):
        logits = self.proposal(x).squeeze(-1).masked_fill(~valid,-1e4)
        signals = (x[:,:,[0,2,4,12]]*valid.unsqueeze(-1)).amax(1)
        return torch.cat((self.missing(signals),logits),1)


def inputs(trace,mode):
    options = list(choices(trace,mode))
    if options:
        return options,torch.tensor([r["vector"] for r in options],dtype=torch.float32)
    return [],torch.zeros(1,14)


def load_policy(folder):
    state = torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)
    net = Policy().eval()
    net.load_state_dict(state["weights"])
    return net,state["threshold"]


@torch.inference_mode()
def decide(trace,net,threshold,mode="semantic_top"):
    rows,x = inputs(trace,mode)
    info = dict(role=trace["role"],anchors=trace["anchors"],alternatives=trace["cues"],
                articles=trace["articles"],passages=sum(d[mode] for d in trace["docs"]),
                candidates=len(rows))
    if not rows:
        return dict(answer=None,reason="no eligible span",search=info)
    score = net(x[None],torch.ones(1,len(rows),dtype=torch.bool)).softmax(1)[0]
    best,i = score[1:].max(0)
    info.update(null=float(score[0]),score=float(best))
    if best<threshold or best<=score[0]:
        return dict(answer=None,reason="insufficient support",search=info)
    item = rows[int(i)]
    d = trace["docs"][item["document"]]
    lo,hi = item["bounds"]
    if d["context"][lo:hi]!=item["answer"]:
        raise ValueError("Broken evidence pointer")
    return dict(answer=item["answer"],reason="historical passage estimate",source=d["source"],
                article_span=[lo+d["start"],hi+d["start"]],context=d["context"],search=info)


def route(q,facts):
    if re.search(r"\b(not|except|never|latest|current|currently|now|today|yesterday)\b",q,re.I):
        return dict(answer=None,reason="unsupported time or negation")
    program = plan(q)
    if program is None:
        return None
    result = facts.execute(program)
    if result["reason"]=="missing link" and len(program.steps)==1:
        return None
    return result
