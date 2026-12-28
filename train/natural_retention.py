"""Isolate task and video improvements from the new symbolic and language paths."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from model_core.multitask import MultitaskPCA,BEGIN
from scripts.omni_eval import video
from train.paired_retention import video_update


def fit_intent(net,data):
    x,h,y,_ = data
    head = net.duration.intent
    original = head.weight.detach().clone()
    with torch.no_grad():
        pred = torch.cat([net.actions(x[ix],h[ix])[0] for ix in torch.arange(len(x)).split(64)])
        base = pred-net.duration(x,h)
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=.003)
    valid = y.ne(-100)&h.ne(BEGIN)
    for _ in range(60):
        logits = base+net.duration(x,h)
        loss = F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        # Encourage the requested tool over a repeat on observed switches.
        previous = h.clamp_max(logits.size(-1)-1)
        gap = logits.gather(-1,previous[...,None])-logits.gather(-1,y.clamp_min(0)[...,None])
        changed = valid & h.ne(y) & h.lt(7)
        margin = F.softplus(gap.squeeze(-1)[changed]).mean()
        cost = loss[valid].mean()+.025*margin+.005*(head.weight-original).square().sum()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        head.weight[BEGIN*logits.size(-1):].copy_(original[BEGIN*logits.size(-1):])


def run(root):
    torch.manual_seed(1109)
    torch.set_num_threads(2)
    folder = root/"private"
    state = torch.load(folder/"natural.pt",map_location="cpu",weights_only=True)
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False).cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if state["schema"]!=schema:
        raise ValueError("Incompatible action features")
    fit_intent(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    video_update(model.core,corpus)
    with torch.no_grad():
        print(json.dumps(video(model.core,corpus,"cuda")),flush=True)
    updated = model.cpu().state_dict()
    for k,v in state["model"].items():
        if k not in ("core.queries.video","duration.intent.weight") and not k.startswith("core.video_head."):
            if not torch.equal(v,updated[k]):
                raise ValueError(f"Unexpected weight update {k}")
    state["model"] = updated
    tmp = folder/"natural_trial.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"natural_trial.pt")


if __name__=="__main__":
    run(Path("train/runs"))
