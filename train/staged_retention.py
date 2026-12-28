"""Use the staged bundle to test task contrast and motion without changing shared weights."""
import json
from pathlib import Path

import torch

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from model_core.multitask import MultitaskPCA,BEGIN
from scripts.omni_eval import video
from train.paired_retention import planner,video_update
from train.review_retention import temporal


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(829)
    folder = root/"private"
    state = torch.load(folder/"staged.pt",weights_only=True,map_location="cpu")
    model = MultitaskPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False).cuda()
    schema,train,test = trajectories.load(folder,"cuda")
    if schema!=state["schema"]:
        raise ValueError("Task vocabulary changed")
    original = model.duration.intent.weight.detach().clone()
    planner(model,train)
    # Protect the first decision, where no event history exists.
    with torch.no_grad():
        width = model.next_action.out_features
        region = slice(BEGIN*width,(BEGIN+1)*width)
        model.duration.intent.weight[region].copy_(original[region])
    print(json.dumps(trajectories.evaluate(model,train,test)),flush=True)
    data = Corpus(root/"omni-data",[],count=10,replay=False)
    for update in (video_update,temporal):
        update(model.core,data)
        with torch.no_grad():
            print(json.dumps(dict(stage=update.__name__,metrics=video(model.core,data,"cuda"))),flush=True)
    updated = model.cpu().state_dict()
    for key,value in state["model"].items():
        if key not in ("core.queries.video","duration.intent.weight") and not key.startswith("core.video_head."):
            if not torch.equal(value,updated[key]):
                raise ValueError("Unexpected change to "+key)
    state["model"] = updated
    tmp = folder/"staged_trial.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"staged_trial.pt")


if __name__=="__main__":
    run(Path("train/runs"))
