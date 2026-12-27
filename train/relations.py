"""Keep evidence and recognition fixed while updating planning and video outputs."""
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.multitask import MultitaskPCA
from scripts.omni_eval import video


def transitions(model,train):
    x,h,y,_ = train
    with torch.no_grad():
        base = torch.cat([model.actions(x[ix],h[ix])[0] for ix in torch.arange(len(x)).split(64)])
    head = model.transitions.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=.03)
    for _ in range(75):
        delta = head(x,h)
        loss = F.cross_entropy((base+delta).transpose(1,2),y)
        loss = loss+.015*head.prompt.weight.square().sum()+.00025*head.pairs.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()


def restore_frames(core,corpus):
    rng = random.Random(93)
    params = [core.queries["video"],*core.video_head.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params,lr=.00009)
    for _ in range(120):
        frames,_,text = corpus.batch("video",10,rng,"cuda")
        z = core.encode(text=text,mask=text.ne(3))
        generated = core.media(z,"video")
        # Penalize static background drift while matching frozen motion features.
        error = generated-frames
        feature = core.video_state(generated).mean(1)
        reference = core.video_state(frames).mean(1)
        loss = error.abs().mean()+error.mean(1).abs().mean()
        loss += .002*(1-F.cosine_similarity(feature,reference).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(93)
    folder = root/"private"
    path = folder/"discovery.pt"
    state = torch.load(path,map_location="cpu",weights_only=True)
    state["config"]["transitions"] = True
    model = MultitaskPCA(**state["config"])
    missing,extra = model.load_state_dict(state["model"],strict=False)
    if extra or set(missing)!={"transitions."+k for k in model.transitions.state_dict()}:
        raise ValueError("Unexpected parent parameters")
    model.requires_grad_(False).eval().cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if state["schema"]!=schema:
        raise ValueError("Unexpected task schema")
    transitions(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    restore_frames(model.core,corpus)
    with torch.no_grad():
        print(json.dumps(video(model.core,corpus,"cuda")),flush=True)
    updated = model.cpu().state_dict()
    for k,v in state["model"].items():
        if not (k.startswith("core.video_head.") or k=="core.queries.video") and not torch.equal(v,updated[k]):
            raise ValueError("Unexpected update to "+k)
    state.update(model=updated,relations_from=checksum(path),
                 competition=torch.load(folder/"competition.pt",weights_only=True))
    tmp = folder/"relations.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"relations.pt")


if __name__=="__main__":
    run(Path("train/runs"))
