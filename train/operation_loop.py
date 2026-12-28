"""Train a causal stopping policy on the observed value of deeper retrieval."""
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from model_core.operation_loop import OperationLoop
from model_core.multitask import MultitaskPCA


def targets(y,tasks):
    # Outcome codes are -1 for abstaining, 0 for nonmatch and 1 for exact.
    value = torch.where(y<0,0.,torch.where(y>0,1.,-.25))
    future = torch.stack((value[:,1:].amax(1),value[:,2]),1)
    improve = future>value[:,:2]
    regress = value[:,2,None]<value[:,:2]
    # When verification finishes, choose between the draft and the revision.
    return torch.stack((torch.cat((tasks,y[:,2:].eq(1)),1),
                        torch.cat((improve,y[:,2:].eq(1),value[:,2:]>value[:,1:2]),1),
                        torch.cat((regress,y[:,2:].eq(0),value[:,2:]<value[:,1:2]),1)),2).float()


def evaluate(y,logits,settings):
    gains = logits[:,:2,1]-logits[:,:2,2]*.25
    exits = torch.where(gains[:,0]<settings[0],0,torch.where(gains[:,1]<settings[1],1,2))
    fallback = (exits==2)&(logits[:,3,2]-logits[:,3,1]>settings[2])
    chosen = torch.where(fallback,1,exits)
    outcome = y.gather(1,chosen[:,None]).flatten()
    return dict(n=len(y),exact=int(outcome.eq(1).sum()),attempts=int(outcome.ge(0).sum()),
                exits=exits.bincount(minlength=3).tolist(),fallback=int(fallback.sum()),
                lost=int(((y[:,2]==1)&(outcome!=1)).sum()),
                gained=int(((y[:,2]!=1)&(outcome==1)).sum()))


def calibrate(y,scores,conservative=False):
    candidates = []
    gains = scores[:,:2,1]-scores[:,:2,2]*.25
    levels = torch.linspace(0,.65,27)
    early_grid,middle_grid = torch.quantile(gains,levels,dim=0).T.tolist()
    risk = scores[:,3,2]-scores[:,3,1]
    for early in early_grid:
        for middle in middle_grid:
            for switch in torch.quantile(risk,torch.linspace(.65,1,8)).tolist():
                cfg = (early,middle,switch)
                m = evaluate(y,scores,cfg)
                saved = 2*m["exits"][0]+m["exits"][1]
                if conservative and m["lost"]:
                    continue
                if not conservative and saved<.4*len(y):
                    continue
                benefit = 5*m["exact"]-m["attempts"]-3*m["lost"]+.005*saved
                candidates.append((benefit,-m["lost"],saved,cfg))
    return max(candidates)[-1] if candidates else (-100.,-100.,100.)


def run(folder):
    torch.set_num_threads(2)
    torch.manual_seed(955)
    state = torch.load(folder/"loop.pt",weights_only=True,map_location="cpu",mmap=True)
    net = MultitaskPCA(**state["config"])
    net.load_state_dict(state["model"])
    blocks = net.core.encoder.eval().requires_grad_(False).cuda()
    model = OperationLoop(state["config"]["width"]).cuda()
    data = [torch.load(folder/f"stage{i}.pt",weights_only=True) for i in range(3)]
    x = data[0]["x"].cuda()
    truth = targets(data[0]["y"],data[0]["tasks"]).cuda()
    weights = ((len(x)-truth.sum(0))/truth.sum(0).clamp_min(1)).clamp(1,15)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for step in range(260):
        idx = torch.randint(len(x),(64,),device="cuda")
        out = model(blocks,x[idx])
        loss = F.binary_cross_entropy_with_logits(out,truth[idx],pos_weight=weights)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==199:
            opt.param_groups[0]["lr"] *= .2
        if step%65==64:
            print(step+1,float(loss.detach()),flush=True)
    model.eval()
    with torch.inference_mode():
        for part in (1,2):
            y = data[part]["y"]
            scores = torch.cat([model(blocks,b.cuda()).cpu() for b in data[part]["x"].split(64)])
            if part==1:
                cfg = calibrate(y,scores)
                safe = calibrate(y,scores,conservative=True)
                torch.save(dict(weights=model.cpu().state_dict(),settings=cfg,conservative=safe),
                           folder/"operations.pt")
                model.cuda()
            print(json.dumps(dict(part=part,settings=cfg,policy=evaluate(y,scores,cfg),
                                  conservative=safe,cautious=evaluate(y,scores,safe),
                                  always=evaluate(y,scores,(-100.,-100.,100.)))),flush=True)


if __name__=="__main__":
    run(Path("train/runs/private"))
