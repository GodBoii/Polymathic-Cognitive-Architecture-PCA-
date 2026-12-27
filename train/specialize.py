"""Train task and video corrections without changing the shared reader or recognizers."""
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


def fit_actions(model,train):
    x,h,y,_ = train
    # Cache the frozen sequence predictions. Give each trajectory equal weight.
    with torch.no_grad():
        base = torch.cat([model.actions(x[i],h[i])[0] for i in torch.arange(len(x)).split(64)])
    head = model.task_skip.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.025)
    for _ in range(60):
        correction = head(x)
        logits = base + correction[:,None]
        cost = F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        loss = (cost.sum(1)/y.ne(-100).sum(1).clamp_min(1)).mean() + .08*correction.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def fit_video(core,corpus):
    rng = random.Random(846)
    params = [core.queries["video"],*core.video_head.parameters()]
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(params,lr=.00035)
    for step in range(400):
        frames,_,text = corpus.batch("video",10,rng,"cuda")
        z = core.encode(text=text,mask=text.ne(3))
        output = core.media(z,"video")
        delta = (output-frames).diff(dim=1)
        # Match real clip representations through a fixed encoder.
        actual = core.video_state(frames).mean(1)
        predicted = core.video_state(output).mean(1)
        features = 1-F.cosine_similarity(actual,predicted).mean()
        loss = F.l1_loss(output,frames)+.5*delta.abs().mean()+.006*features
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        if (step+1)%100==0:
            print(json.dumps(dict(step=step+1,loss=float(loss.detach()))),flush=True)


def run(root):
    torch.manual_seed(846)
    torch.set_num_threads(2)
    folder = root/"private"
    path = folder/"pca.pt"
    state = torch.load(path,map_location="cpu",weights_only=True)
    schema,train,test = trajectories.load(folder,"cuda")
    if schema!=state["schema"]:
        raise ValueError("Task vocabulary changed")
    state["config"]["task_skip"] = True
    model = MultitaskPCA(**state["config"])
    missing,extra = model.load_state_dict(state.pop("model"),strict=False)
    if missing!=["task_skip.weight"] or extra:
        raise ValueError("Unexpected parent weights")
    model.eval().requires_grad_(False).cuda()
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    for stage in ("before","after"):
        if stage=="after":
            fit_actions(model,train)
            fit_video(model.core,corpus)
        with torch.no_grad():
            print(json.dumps(dict(stage=stage,tools=trajectories.evaluate(model,train,test),
                                  video=video(model.core,corpus,"cuda"))),flush=True)
    state.update(model=model.cpu().state_dict(),specialized_from=checksum(path))
    tmp = folder/"specialized.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"specialized.pt")


if __name__=="__main__":
    run(Path("train/runs"))
