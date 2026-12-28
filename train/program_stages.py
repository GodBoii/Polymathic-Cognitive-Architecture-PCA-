"""Train stage-specific adapters with goal, path and corrupted-step supervision."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_pipeline.loop_questions import LABELS,VOCAB,dataset,programs
from model_core.middle_loop import MiddleLoop
from model_core.multitask import MultitaskPCA
from model_core.program_stages import ProgramStages,program_ids
from train.middle_loop import batch


def labels(y):
    length = y.ne(0).sum(1)
    return length-1,y.gather(1,(length-1)[:,None]).flatten()


def corrupt(y):
    offset = torch.randint(1,len(LABELS),y.shape,device=y.device)
    return torch.where(torch.rand(y.shape,device=y.device)<.35,(y+offset)%len(LABELS),y)


@torch.no_grad()
def measure(model,blocks,reader,data):
    x,y = data
    count,goal = labels(y)
    model.eval()
    results = [model(blocks,reader,b) for b in x.split(64)]
    out = {k:torch.cat([r[k] for r in results]) for k in results[0]}
    draft = out["binding"].argmax(-1).eq(y).all(1)
    final = program_ids(out).eq(y).all(1)
    noisy = corrupt(y)
    checks = torch.cat([model(blocks,reader,b,p)["valid"] for b,p in zip(x.split(64),noisy.split(64))])
    bad = noisy.ne(y)
    return dict(n=len(x),length=int(count.eq(out["count"].argmax(1)).sum()),
                goal=int(goal.eq(out["goal"].argmax(1)).sum()),draft=int(draft.sum()),final=int(final.sum()),
                fixed=int((~draft&final).sum()),lost=int((draft&~final).sum()),
                detected=int(((checks<0)&bad).sum()),corrupted=int(bad.sum()),
                false_flags=int(((checks<0)&~bad).sum()),intact=int((~bad).sum()))


def run(folder):
    torch.set_num_threads(2)
    torch.manual_seed(112)
    state = torch.load(folder/"loop.pt",map_location="cpu",weights_only=True,mmap=True)
    core = MultitaskPCA(**state["config"])
    core.load_state_dict(state["model"])
    blocks = core.core.encoder.requires_grad_(False).eval().cuda()
    width = state["config"]["width"]
    reader = MiddleLoop(width,len(VOCAB)+1,len(LABELS))
    reader.load_state_dict(state["loop"]["weights"])
    reader.requires_grad_(False).eval().cuda()
    model = ProgramStages(width,len(LABELS)).cuda()
    for layer in (model.binding,model.correction):
        layer.load_state_dict(reader.readout[-1].state_dict())
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    train,dev,test = [batch(dataset(paths,451+i,48),"cuda") for i,paths in enumerate(programs())]
    x,y = train
    for step in range(450):
        ix = torch.randint(len(x),(32,),device="cuda")
        gold = y[ix]
        count,goal = labels(gold)
        proposal = corrupt(gold)
        out = model(blocks,reader,x[ix],proposal)
        cost = F.cross_entropy(out["count"],count)+F.cross_entropy(out["goal"],goal)
        cost += F.cross_entropy(out["binding"].transpose(1,2),gold)
        cost += F.cross_entropy(out["corrected"].transpose(1,2),gold)
        cost += 2*F.binary_cross_entropy_with_logits(out["valid"],proposal.eq(gold).float())
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%100==0:
            print(step+1,float(cost.detach()),flush=True)
    print(json.dumps(dict(dev=measure(model,blocks,reader,dev))),flush=True)
    print(json.dumps(dict(test=measure(model,blocks,reader,test))),flush=True)
    torch.save(model.cpu().state_dict(),folder/"program_stages.pt")


if __name__=="__main__":
    run(Path("train/runs/private"))
