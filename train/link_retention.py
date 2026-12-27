"""Train isolated planning and video corrections from the relations checkpoint."""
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


def planner(model,train):
    x,h,y,_ = train
    with torch.no_grad():
        base = torch.cat([model.actions(x[ix],h[ix])[0] for ix in torch.arange(len(x)).split(64)])
    head = model.duration.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=.025)
    for _ in range(60):
        scores = base+head(x,h)
        loss = F.cross_entropy(scores.transpose(1,2),y)
        loss += .02*head.intent.weight.square().sum()+.0002*head.duration.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()


def motion(core,corpus):
    rng = random.Random(117)
    params = [core.queries["video"],*core.video_head.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params,lr=.00008)
    for _ in range(160):
        real,_,text = corpus.batch("video",10,rng,"cuda")
        pred = core.media(core.encode(text=text,mask=text.ne(3)),"video")
        # Compare coarse motion magnitudes to tolerate offsets in the action phase.
        def energy(frames):
            change = frames.diff(dim=1).abs().mean((1,2))
            return F.avg_pool2d(change,8)
        feature = core.video_state(pred).mean(1)
        reference = core.video_state(real).mean(1)
        loss = F.l1_loss(pred,real)+.75*F.l1_loss(energy(pred),energy(real))
        loss += .002*(1-F.cosine_similarity(feature,reference).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(117)
    folder = root/"private"
    path = folder/"relations.pt"
    state = torch.load(path,map_location="cpu",weights_only=True)
    state["config"]["duration"] = True
    model = MultitaskPCA(**state["config"])
    missing,extra = model.load_state_dict(state["model"],strict=False)
    if extra or set(missing)!={"duration."+k for k in model.duration.state_dict()}:
        raise ValueError("Unexpected parent parameters")
    model.requires_grad_(False).eval().cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if state["schema"]!=schema:
        raise ValueError("Unexpected task schema")
    planner(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    motion(model.core,corpus)
    with torch.no_grad():
        print(json.dumps(video(model.core,corpus,"cuda")),flush=True)
    updated = model.cpu().state_dict()
    for k,v in state["model"].items():
        if not (k.startswith("core.video_head.") or k=="core.queries.video") and not torch.equal(v,updated[k]):
            raise ValueError("Unexpected update to "+k)
    state.update(model=updated,linked_from=checksum(path))
    tmp = folder/"motion.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"motion.pt")


if __name__=="__main__":
    run(Path("train/runs"))
