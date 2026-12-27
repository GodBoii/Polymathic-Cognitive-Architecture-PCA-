"""Evaluate selective updates on failures and temporal alignment without changing QA."""
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.multitask import MultitaskPCA,FAILED
from scripts.omni_eval import video


def planner(model,train):
    x,h,y,_ = train
    with torch.no_grad():
        frozen = torch.cat([model.actions(x[ix],h[ix])[0] for ix in torch.arange(len(x)).split(64)])
        base = frozen-model.transitions(x,h)
    head = model.transitions.requires_grad_(True)
    anchor = [p.detach().clone() for p in head.parameters()]
    opt = torch.optim.AdamW(head.parameters(),lr=.007)
    for _ in range(40):
        logits = base+head(x,h)
        loss = F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        recovery = h.eq(FAILED)
        drift = sum((p-original).square().sum() for p,original in zip(head.parameters(),anchor))
        objective = (loss*(1+2*recovery)).sum()/y.ne(-100).sum()+.003*drift
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()


def temporal(core,corpus):
    params = [core.queries["video"],*core.video_head.parameters()]
    for p in params:
        p.requires_grad_(True)
    rng = random.Random(667)
    opt = torch.optim.AdamW(params,lr=.00007)
    for _ in range(160):
        real,_,text = corpus.batch("video",10,rng,"cuda")
        pred = core.media(core.encode(text=text,mask=text.ne(3)),"video")
        # Match signed frame changes over several spatial scales.
        delta = (pred-real).diff(dim=1).mean(2)
        temporal_error = sum(F.avg_pool2d(delta,size).abs().mean() for size in (2,8))/2
        feature = core.video_state(pred).mean(1)
        target = core.video_state(real).mean(1)
        loss = F.l1_loss(pred,real)+.5*temporal_error+.001*(1-F.cosine_similarity(feature,target).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(667)
    folder = root/"private"
    state = torch.load(folder/"linked.pt",map_location="cpu",weights_only=True)
    state["review_from"] = checksum(folder/"linked.pt")
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.requires_grad_(False).eval().cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if schema!=state["schema"]:
        raise ValueError("Vocabulary changed")
    planner(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    temporal(model.core,corpus)
    with torch.no_grad():
        print(json.dumps(video(model.core,corpus,"cuda")),flush=True)
    updated = model.cpu().state_dict()
    for key,value in state["model"].items():
        if key.startswith(("core.video_head.","transitions.")) or key=="core.queries.video":
            continue
        if not torch.equal(value,updated[key]):
            raise ValueError("Unexpected shared weight update: "+key)
    state["model"] = updated
    tmp = folder/"temporal.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"temporal.pt")


if __name__=="__main__":
    run(Path("train/runs"))
