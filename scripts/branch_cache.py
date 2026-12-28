"""Replay alternative search orders. Re-query body search without knowledge of future aliases."""
from pathlib import Path
import torch

from model_core.recheck import acquire,open_search
from model_core.library import open_index
from model_core.staged import initial,expanded
from model_core.inference import Session
from model_core.researcher import read


def branches(q,items,search,db,state,session):
    start = [r for r in items if not r["doc"].get("recheck") and "mention" not in r["doc"]]
    archive = [r for r in items if "mention" in r["doc"]]
    later = [r for r in items if r["doc"].get("recheck")]
    body = acquire(search,db,q,[r["doc"] for r in start])
    cached = {}
    for r in archive+later:
        cached.setdefault(r["doc"]["source"],[]).append(r)
    immediate = []
    for d in body:
        if d["source"] not in cached or cached[d["source"]][0]["doc"]["context"]!=d["context"]:
            immediate.extend(read(session,[(q,d)],depth=5)[0])
            continue
        immediate.extend(dict(r,doc=d) for r in cached[d["source"]])
    # State order: initial, archive, body, both. Reuse original votes only for identical text.
    return [initial(q,group,state["competition"],state["abstain"]) for group in (start,start+archive)]+[
        expanded(q,start,immediate,state),expanded(q,start+archive,later,state)]


def run(root):
    torch.set_num_threads(2)
    folder = root/"private"
    state = torch.load(folder/"staged.pt",map_location="cpu",mmap=True,weights_only=True)
    db = open_index(root/"library/abstracts.sqlite")
    search = open_search(root/"library")
    session = Session(folder/"staged.pt",device="cuda")
    try:
        for part in (1,0,2):
            samples = torch.load(folder/f"arbitration{part}.pt",weights_only=True)
            features,values = [],[]
            for q,a,_,_,_,items in samples:
                steps = branches(q,items,search,db,state,session)
                answers = [s.verdict.render()["answer"] for s in steps]
                features.append(torch.stack([s.features for s in steps]))
                values.append([int(v==a) if v is not None else -1 for v in answers])
            data = dict(x=torch.stack(features),y=torch.tensor(values))
            path = folder/f"branches{part}.pt"
            torch.save(data,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(part,len(samples),data["y"].eq(1).sum(0).tolist(),flush=True)
    finally:
        session.close()
        db.close()
        search.close()


if __name__=="__main__":
    run(Path("train/runs"))
