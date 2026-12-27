"""Train a tied edge selector on one and two steps and test longer unseen graphs."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from data_pipeline.loop_questions import LABELS
from model_core.edge_loop import EdgeLoop


def examples(batch,depth,device):
    # Random local IDs remove stable associations between names and answers.
    size = 13
    nodes = torch.rand(batch,size-1,device=device).argsort(1)+1
    kinds = torch.randint(1,len(LABELS)-1,(batch,depth),device=device)
    start = nodes[:,0]
    path = nodes[:,1:depth+1]
    targets = path.clone()
    absent = torch.rand(batch,device=device)<.25
    missing = torch.randint(depth,(batch,),device=device)
    edges = []
    for step in range(depth):
        src = nodes[:,step]
        kind = kinds[:,step]
        offset = torch.randint(1,len(LABELS)-2,(batch,),device=device)
        distractor = (kind-1+offset)%(len(LABELS)-2)+1
        drop = absent & (missing==step)
        edges.append(torch.stack((src,kind.masked_fill(drop,0),path[:,step]),1))
        edges.append(torch.stack((src,distractor,nodes[:,-1]),1))
        edges.append(torch.stack((nodes[:,-2],kind,nodes[:,-3]),1))
        targets[absent & (missing<=step),step] = 0
    triples = torch.stack(edges,1)
    order = torch.rand(triples.shape[:2],device=device).argsort(1)
    return (start,kinds,triples.gather(1,order[:,:,None].expand(-1,-1,3)),size),targets


def run(folder):
    torch.manual_seed(814)
    torch.set_num_threads(2)
    model = EdgeLoop(len(LABELS)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.04)
    for step in range(400):
        data,gold = examples(128,1+step%2,"cuda")
        probs = model(*data)
        loss = F.nll_loss(probs.clamp_min(1e-12).log().transpose(1,2),gold)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        for depth in (1,2,3,4,5,6):
            data,gold = examples(1024,depth,"cuda")
            trace = model(*data)
            guess = trace[:,-1].argmax(-1)
            present = gold[:,-1]!=0
            print(json.dumps(dict(depth=depth,n=len(guess),complete=int(present.sum()),
                                  exact=int(guess.eq(gold[:,-1]).sum()),
                                  one_pass_complete=int((trace[:,0].argmax(-1).eq(gold[:,-1])&present).sum()),
                                  missing_guesses=int((~present & guess.ne(0)).sum()))))
    torch.save(model.cpu().state_dict(),folder/"edge_loop.pt")


if __name__=="__main__":
    run(Path("train/runs/private"))
