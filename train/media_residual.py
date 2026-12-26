"""Fit isolated prompt-conditioned corrections to frozen direct media outputs."""
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.adaptive import Expanded
from data_pipeline.omni_fetch import checksum
from scripts.omni_eval import load


class Correction(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.shape = {"speech":(1,43,7), "scene":(3,16,16), "video":(12,16,16)}[kind]
        self.project = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),
                                     nn.Linear(128,self.shape[0]*self.shape[1]*self.shape[2]))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, base, z):
        delta = self.project(z.mean(1)).reshape(-1,*self.shape)
        correction = F.interpolate(delta,size=base.shape[-2:],mode="bilinear",align_corners=False)
        result = base+.2*correction.reshape_as(base)
        return result.clamp_min(0) if self.kind=="speech" else result.clamp(-1,1)


@torch.no_grad()
def direct(model, kind, text):
    z = model.encode(text=text,mask=text.ne(3))
    if kind=="speech":
        base = F.softplus(model.sound(z.mean(1)).reshape(-1,129,49))
    elif kind=="scene":
        base = model.high_resolution(z)
    else:
        base = model.media(z,"video")
    return base,z


def error(kind,pred,target):
    delta = pred-target
    if kind=="speech":
        return delta.square().mean()
    return delta.abs().mean()


def inputs(model,data,kind,rng,ix=None):
    target,_,text = data.batch(kind,12,rng,"cuda",test=ix is not None,selected=ix)
    if kind=="speech":
        target = model.spectrum(target)
    return (*direct(model,kind,text),target)


@torch.no_grad()
def evaluate(model,head,data,ix):
    kind = head.kind
    scores = torch.zeros(4,device="cuda")
    for i in range(0,len(ix),16):
        base,z,target = inputs(model,data,kind,None,ix[i:i+16])
        pred = head(base,z)
        for j,x in enumerate([base,pred,base.roll(1,0),pred.roll(1,0)]):
            scores[j] += len(base)*error(kind,x,target)
    return dict(zip(("base","corrected","wrong","corrected_wrong"),(scores/len(ix)).tolist()))


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(23)
    rng = random.Random(23)
    path = root/"continual/latest.pt"
    model,meta,_,_ = load(path,"cuda")
    model.requires_grad_(False)
    data = Expanded(root/"omni-data",meta["history"],replay=False)
    artifact = dict(parent=checksum(path),heads={})
    for kind in ("video","speech","scene"):
        head = Correction(meta["width"],kind).cuda()
        opt = torch.optim.AdamW(head.parameters(),lr=.002)
        if kind=="scene":
            _,dev,test = data.extended[kind]
        else:
            train_ids,test = data.indices[kind]
            rng.shuffle(train_ids)
            n = max(10,len(train_ids)//10)
            dev = train_ids[:n]
            data.indices[kind][0] = train_ids[n:]
        best = float("inf")
        chosen = None
        for step in range(1,301):
            base,z,target = inputs(model,data,kind,rng)
            pred = head(base,z)
            loss = error(kind,pred,target)
            if kind=="video":
                loss += .25*(pred-target).diff(dim=1).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step%100==0:
                dev_report = evaluate(model,head,data,dev)
                if dev_report["corrected"] < best:
                    best = dev_report["corrected"]
                    chosen = {k:v.cpu().clone() for k,v in head.state_dict().items()}
        head.load_state_dict(chosen)
        enabled = best < dev_report["base"]
        if enabled:
            artifact["heads"][kind] = chosen
        print(json.dumps(dict(kind=kind,enabled=enabled,n=len(test),dev=best,base=dev_report["base"],
                              test=evaluate(model,head,data,test))),flush=True)
    out = root/"recovery/media.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(artifact,out)


if __name__=="__main__":
    train(Path("train/runs"))
