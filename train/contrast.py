"""Train on out-of-sample proposals. Tune only on development questions."""
import json
from pathlib import Path

import torch

from data_pipeline.omni_fetch import checksum
from model_core.contrast import Contrast,describe
from model_core.reader import words
from model_core.reasoning import conflict,supports_relation
from train.joint import marginal


def load_rows(path,training=False):
    pieces = []
    with path.open(encoding="utf8") as stream:
        for i,line in enumerate(stream):
            text,q,refs,pairs,scores,check,rel = json.loads(line)
            tokens = words(text)
            spans = [(tokens[a].start(),tokens[b].end()) if b<len(tokens) else (0,0) for a,b in pairs]
            target = [s>-1000 and text[a:b] in refs for s,(a,b) in zip(scores,spans)]
            if training and not any(target):
                continue
            valid = [True]*len(scores)
            if not training:
                valid = [b>a and any(c.isalnum() for c in text[a:b]) and supports_relation(q,text,(a,b))
                         for a,b in spans]
                if conflict(q,text):
                    valid = [False]*len(scores)
            pieces.append((torch.tensor(describe(text,q,pairs),dtype=torch.float32),
                           torch.tensor(scores),torch.tensor(check),torch.tensor(rel),
                           torch.tensor(target),torch.tensor(valid)))
            if i and i%4000==0:
                print(path.name,i,flush=True)
    return tuple(torch.stack(col).cuda() for col in zip(*pieces))


@torch.no_grad()
def measure(data,correction,threshold,power):
    _,scores,checks,rel,target,valid = data
    best = (scores+correction).argmax(1)
    base = scores.argmax(1)
    idx = torch.arange(len(best),device=best.device)
    def result(choice):
        score = checks[idx,choice].sigmoid().pow(power)*rel.sigmoid()
        return (score>=threshold)&valid[idx,choice]
    keep = result(best)
    exact = target[idx,best]
    old = target[idx,base]
    return dict(n=len(idx),ranked=int(exact.sum()),accepted=int(keep.sum()),correct=int((keep&exact).sum()),
                gained=int((exact&~old).sum()),lost=int((old&~exact).sum()),
                misses=int((target.any(1)&~exact).sum()))


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(549)
    folder = root/"contrast"
    parent = root/"joint/selected.pt"
    if checksum(parent)!=(folder/"parent.sha256").read_text():
        raise ValueError("Regenerate predictions for this checkpoint")
    state = torch.load(parent,weights_only=True,map_location="cpu",mmap=True)
    _,_,power,threshold = state["selection"]
    settings = [(threshold,power),(state["strict_threshold"],1.)]
    dev = load_rows(folder/"dev.jsonl")
    x,score,_,_,y,_ = load_rows(folder/"train.jsonl",True)
    net = Contrast().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    best = measure(dev,0,*settings[0])
    print(json.dumps(dict(training=len(x),baseline=best)),flush=True)
    quality = (best["ranked"],best["correct"])
    selected = None
    for epoch in range(10):
        net.train()
        for ix in torch.randperm(len(x),device="cuda").split(128):
            opt.zero_grad(set_to_none=True)
            delta = net(x[ix])
            # The residual must distinguish the correct span from the parent's strongest rivals.
            cost = marginal(score[ix]+delta,y[ix]) + .002*delta.square().mean()
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            correction = net(dev[0])
        for scale in (.25,.5,.75,1.,1.25):
            report = measure(dev,scale*correction,*settings[0])
            if (report["ranked"],report["correct"])>quality:
                quality = (report["ranked"],report["correct"])
                selected = dict(epoch=epoch+1,scale=scale,weights={k:v.cpu().clone() for k,v in net.state_dict().items()})
                print(json.dumps(dict(epoch=epoch+1,scale=scale,dev=report)),flush=True)
    if selected is None:
        print("No development improvement")
        return
    net.load_state_dict(selected["weights"])
    for name in ("test","external"):
        data = load_rows(folder/(name+".jsonl"))
        with torch.no_grad():
            delta = selected["scale"]*net(data[0])
        for cutoff,exponent in settings:
            print(json.dumps(dict(split=name,power=exponent,baseline=measure(data,0,cutoff,exponent),
                                  contrast=measure(data,delta,cutoff,exponent))),flush=True)
    state["contrast"] = selected
    torch.save(state,folder/"model.tmp")
    (folder/"model.tmp").replace(folder/"selected.pt")


if __name__=="__main__":
    train(Path("train/runs"))
