"""Build a separate local bundle for evidence discovery and task conditioning."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from data_pipeline import trajectories
from data_pipeline.omni_fetch import checksum
from data_pipeline.place_memory import collect,fit
from model_core.library import open_index
from model_core.multitask import MultitaskPCA


def train_context(model,rows):
    x,h,y,_ = rows
    with torch.no_grad():
        base = torch.cat([model.actions(x[ix],h[ix])[0] for ix in torch.arange(len(x)).split(64)])
    head = model.action_context.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=.03)
    for _ in range(100):
        delta = head(x,h)
        cost = F.cross_entropy((base+delta).transpose(1,2),y)
        loss = cost + .02*head.prompt.weight.square().sum() + .0003*head.events.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()


def build(root):
    torch.manual_seed(104)
    torch.set_num_threads(2)
    folder = root/"private"
    path = folder/"pca.pt"
    state = torch.load(path,weights_only=True,map_location="cpu")
    schema,train,test = trajectories.load(folder,"cuda")
    if schema!=state["schema"]:
        raise ValueError("Task vocabulary changed")
    state["config"].update(action_context=True,ordinal=True)
    model = MultitaskPCA(**state["config"])
    missing,extra = model.load_state_dict(state["model"],strict=False)
    if extra or set(missing)!={"action_context."+k for k in model.action_context.state_dict()}:
        raise ValueError("Unexpected parent weights")
    model.eval().requires_grad_(False).cuda()
    train_context(model,train)
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    db = open_index(root/"library/encyclopedia.sqlite")
    try:
        state["place_links"] = fit(collect(db))
    finally:
        db.close()
    state["model"] = model.cpu().state_dict()
    state["discovery_from"] = checksum(path)
    video = torch.load(folder/"specialized.pt",weights_only=True,map_location="cpu",mmap=True)
    if video["specialized_from"]!=state["discovery_from"]:
        raise ValueError("Video model has a different parent")
    for key in state["model"]:
        if key.startswith("core.video_head.") or key=="core.queries.video":
            state["model"][key] = video["model"][key]
    for name in ("discovery","wide"):
        if name=="wide":
            state["span_verifier"] = torch.load(folder/"verifier.pt",weights_only=True)
        tmp = folder/(name+".tmp")
        torch.save(state,tmp)
        tmp.replace(folder/(name+".pt"))


if __name__=="__main__":
    build(Path("train/runs"))
