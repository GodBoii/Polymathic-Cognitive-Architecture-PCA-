"""Local next-event controls. Never print individual prompts, events or tool arguments."""
from pathlib import Path
import json

import torch

from data_pipeline.trajectories import load
from model_core.inference import Session
from model_core.multitask import BEGIN,FAILED
from train.multitask import date_check


@torch.inference_mode()
def evaluate(session,root):
    _,train,test = load(root,"cpu")
    x,h,y,_ = test
    prefix = h.clone()
    prefix[prefix==FAILED] = BEGIN
    controls = {"actual":(x,h),"task_only":(x,torch.full_like(h,BEGIN)),
                "history_only":(torch.zeros_like(x),h),"failure_hidden":(x,prefix)}
    for name,(query,events) in controls.items():
        predicted = session.model.actions(query,events)[0].argmax(-1)
        matches = predicted.eq(y)
        valid = y!=-100
        report = {}
        for kind,mask in (("all",valid),("after_failure",valid&(h==FAILED)),("first",valid&(h==BEGIN)),
                          ("change",valid&(h!=y)&(h!=BEGIN)&(h!=FAILED))):
            report[kind] = [int((matches&mask).sum()),int(mask.sum())]
        print(json.dumps({name:report}),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs/private")
    with Session(root/"pca.pt",library=root.parent/"library") as session:
        evaluate(session,root)
        years = torch.tensor([[int(r[1][:4])-1500,int(r[2][:4])-1500] for r in session.timeline.rows])
        print(json.dumps(date_check(session.model,years)))
