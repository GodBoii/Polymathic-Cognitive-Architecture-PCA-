"""Check isolation, compositional recall and acquisition without exporting private samples."""
import json
from pathlib import Path

import torch

from data_pipeline.place_memory import collect,held
from model_core.inference import Session
from train.multitask import date_check


def audit(root):
    torch.set_num_threads(2)
    folder = root/"private"
    parent,child = [torch.load(folder/name,weights_only=True,map_location="cpu",mmap=True)
                    for name in ("pca.pt","discovery.pt")]
    for key,value in parent["model"].items():
        if key!="core.queries.video" and not key.startswith("core.video_head."):
            if not torch.equal(value,child["model"][key]):
                raise ValueError(f"Unexpected update to {key}")
    for name in ("pca.pt","discovery.pt"):
        with Session(folder/name,library=root/"library") as s:
            years = torch.tensor([[int(r[1][:4])-1500,int(r[2][:4])-1500] for r in s.timeline.rows])
            graph = s.graph
            born = [a for a,k in graph.edges if k=="born_in"]
            answers = [graph.follow(a,("born_in","located_in")) for a in born]
            print(json.dumps(dict(name=name,dates=date_check(s.model,years),subjects=len(born),
                                  chains=sum(bool(v and v.bounds) for v in answers))),flush=True)
            if graph.resolve:
                test = [(a,target) for a,link,target,_ in collect(s.library) if held(a)]
                matches = 0
                for subject,target in test:
                    result = graph.follow(subject,("located_in",))
                    if result and result.bounds and result.render()["answer"].casefold()==target:
                        matches += 1
                print(json.dumps(dict(held=len(test),matched_destination=matches)),flush=True)


if __name__=="__main__":
    audit(Path("train/runs"))
