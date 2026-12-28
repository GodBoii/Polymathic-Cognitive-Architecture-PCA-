"""Isolated motion calibration with an equal-step pixel-loss control."""
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline.omni_batches import Corpus
from model_core.multitask import MultitaskPCA
from scripts.omni_eval import batches, video


def motion(frames):
    delta = frames.diff(dim=1).abs().mean(2)
    return torch.cat([F.avg_pool2d(delta,k).flatten(1) for k in (8,16)],1)


@torch.no_grad()
def metrics(core,data):
    report = video(core,data,"cuda")
    real,labels,text = next(batches(data,"video","cuda",32))
    fake = core.media(core.encode(text=text,mask=text.ne(3)),"video")
    report["motion_error"] = F.l1_loss(motion(real),motion(fake)).item()
    report["generated_hits"] = int((core.action(core.video_state(fake).mean(1)).argmax(1)==labels).sum())
    print({k:v for k,v in report.items() if not isinstance(v,list)},flush=True)


def bundle(folder):
    """Build a separate renderable trial without changing the parent."""
    parent = torch.load(folder/"natural.pt",map_location="cpu",weights_only=True)
    delta = torch.load(folder/"detail.pt",map_location="cpu",weights_only=True)
    expected = {k for k in parent["model"] if k=="core.queries.video" or k.startswith("core.video_head.")}
    if set(delta)!=expected:
        raise ValueError("Unexpected video weights")
    parent["model"].update(delta)
    torch.save(parent,folder/"detail_trial.tmp")
    (folder/"detail_trial.tmp").replace(folder/"detail_trial.pt")


def run(root):
    torch.manual_seed(827)
    torch.set_num_threads(2)
    folder = root/"private"
    state = torch.load(folder/"natural.pt",map_location="cpu",weights_only=True)
    model = MultitaskPCA(**state["config"]).eval().requires_grad_(False).cuda()
    data = Corpus(root/"omni-data",[],count=10,replay=False)
    core = model.core
    for weight,retain in ((0.,False),(.65,False),(.65,True)):
        model.load_state_dict(state["model"])
        if not weight:
            metrics(core,data)
        params = [core.queries["video"],*core.video_head.parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params,lr=.00008)
        rng = random.Random(827)
        for _ in range(240):
            real,labels,text = data.batch("video",12,rng,"cuda")
            pred = core.media(core.encode(text=text,mask=text.ne(3)),"video")
            loss = F.l1_loss(pred,real)+weight*F.l1_loss(motion(pred),motion(real))
            if retain:
                logits = core.action(core.video_state(pred).mean(1))
                loss += .003*F.cross_entropy(logits,labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        metrics(core,data)
    delta = {}
    for key,value in model.state_dict().items():
        if key=="core.queries.video" or key.startswith("core.video_head."):
            delta[key] = value.cpu()
        elif not torch.equal(value.cpu(),state["model"][key]):
            raise RuntimeError(key)
    torch.save(delta,folder/"detail.tmp")
    (folder/"detail.tmp").replace(folder/"detail.pt")


if __name__=="__main__":
    run(Path("train/runs"))
    bundle(Path("train/runs/private"))
