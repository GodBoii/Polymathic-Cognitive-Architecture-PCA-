"""Compare tied middle blocks under matched questions, initialization and update count."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.loop_questions import LABELS,VOCAB,dataset,encode,programs
from model_core.middle_loop import MiddleLoop
from model_core.multitask import MultitaskPCA


def batch(rows,device):
    ids = pad_sequence([encode(q) for q in rows],batch_first=True)
    return ids.to(device),torch.tensor(list(rows.values()),device=device)


@torch.no_grad()
def measure(module,blocks,data,mode,depth):
    module.eval()
    x,y = data
    scores = torch.cat([module(blocks,b,mode,depth)[-1] for b in x.split(64)])
    good = scores.argmax(-1).eq(y).all(1)
    triple = y[:,2]!=0
    return dict(n=len(y),exact=int(good.sum()),three=int((good&triple).sum()),n_three=int(triple.sum()))


def fit(blocks,width,data,mode,depth,seed,updates=220):
    torch.manual_seed(seed)
    module = MiddleLoop(width,len(VOCAB)+1,len(LABELS)).cuda()
    opt = torch.optim.AdamW(module.parameters(),lr=.0025)
    x,y = data
    for step in range(updates):
        idx = torch.randint(len(x),(32,),device=x.device)
        trace = module(blocks,x[idx],mode,depth)
        losses = [F.cross_entropy(scores.transpose(1,2),y[idx]) for scores in trace]
        loss = losses[-1]+.25*sum(losses[:-1])/max(1,depth-1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==updates*3//4:
            opt.param_groups[0]["lr"] *= .3
    return module


def run(folder):
    torch.set_num_threads(2)
    state = torch.load(folder/"verified_choice.pt",map_location="cpu",weights_only=True,mmap=True)
    base = MultitaskPCA(**state["config"])
    base.load_state_dict(state["model"])
    blocks = base.core.encoder.requires_grad_(False).eval().cuda()
    train,dev,test = [batch(dataset(paths,451+i,48),"cuda") for i,paths in enumerate(programs())]
    print("Split sizes",len(train[0]),len(dev[0]),len(test[0]),flush=True)
    results = []
    for mode,depth in (("direct",1),("direct",3),("residual",3),("gated",3)):
        module = fit(blocks,state["config"]["width"],train,mode,depth,811)
        report = measure(module,blocks,dev,mode,depth)
        print(json.dumps(dict(mode=mode,depth=depth,dev=report)),flush=True)
        results.append((report["exact"],mode,depth,module))
    # Choose among looped models by development exact, then development loss.
    def quality(result):
        hits,mode,depth,module = result
        with torch.no_grad():
            logits = torch.cat([module(blocks,b,mode,depth)[-1] for b in dev[0].split(64)])
            return hits,-float(F.cross_entropy(logits.transpose(1,2),dev[1]))
    best = max(results[1:],key=quality)
    for _,mode,depth,module in results:
        metrics = {d:measure(module,blocks,test,mode,d) for d in (1,2,3,5)}
        print(json.dumps(dict(mode=mode,depth=depth,test=metrics)),flush=True)
    _,mode,depth,module = best
    torch.save({f"{m}{d}":net.cpu().state_dict() for _,m,d,net in results},
               folder/"loop_modes.pt")
    state["loop"] = dict(mode=mode,depth=depth,weights=module.cpu().state_dict(),
                         vocab=VOCAB,labels=LABELS)
    tmp = folder/"middle.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"middle.pt")
    print("Selected",mode,depth,flush=True)


if __name__=="__main__":
    run(Path("train/runs/private"))
