"""Test task conditioning with shuffled controls and class-specific motion with a frozen backbone."""
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from model_core.multitask import MultitaskPCA
from scripts.omni_eval import video


def planner(model,train):
    x,h,y,_ = train
    control = x.roll(1,0)
    with torch.no_grad():
        def base(q):
            scores = torch.cat([model.actions(q[i],h[i])[0] for i in torch.arange(len(q)).split(64)])
            return scores-model.duration(q,h)
        actual,shuffled = base(x),base(control)
    head = model.duration
    head.intent.requires_grad_(True)
    anchor = head.intent.weight.detach().clone()
    opt = torch.optim.AdamW(head.intent.parameters(),lr=.004)
    valid = y.ne(-100)
    for _ in range(45):
        def error(scores):
            losses = F.cross_entropy(scores.transpose(1,2),y,reduction="none")
            return losses.sum(1)/valid.sum(1).clamp_min(1)
        real = error(actual+head(x,h))
        other = error(shuffled+head(control,h))
        loss = real.mean()+.15*F.softplus(real-other).mean()+.008*(head.intent.weight-anchor).square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.intent.parameters(),1.,error_if_nonfinite=True)
        opt.step()


def video_update(core,data):
    params = [core.queries["video"],*core.video_head.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params,lr=.00005)
    rng = random.Random(601)
    for _ in range(120):
        real,labels,text = data.batch("video",12,rng,"cuda")
        pred = core.media(core.encode(text=text,mask=text.ne(3)),"video")
        def motion(frames):
            energy = frames.diff(dim=1).abs().mean(2)
            return F.normalize(F.avg_pool2d(energy,8).flatten(1),dim=1)
        positives = labels[:,None].eq(labels[None,:]).float()
        logits = 6*motion(pred)@motion(real).T
        loss = F.l1_loss(pred,real)+.003*F.cross_entropy(logits,positives/positives.sum(1,keepdim=True))
        loss += .002*(1-F.cosine_similarity(core.video_state(pred).mean(1),core.video_state(real).mean(1)).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(601)
    folder = root/"private"
    state = torch.load(folder/"selective.pt",weights_only=True,map_location="cpu")
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False).cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if schema!=state["schema"]:
        raise ValueError("Task vocabulary changed")
    planner(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    data = Corpus(root/"omni-data",[],count=10,replay=False)
    video_update(model.core,data)
    with torch.no_grad():
        print(json.dumps(video(model.core,data,"cuda")),flush=True)
    updated = model.cpu().state_dict()
    for k,v in state["model"].items():
        if k not in ("core.queries.video","duration.intent.weight") and not k.startswith("core.video_head."):
            if not torch.equal(v,updated[k]):
                raise ValueError("Unexpected change to "+k)
    state["model"] = updated
    tmp = folder/"paired_trial.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"paired_trial.pt")


if __name__=="__main__":
    run(Path("train/runs"))
