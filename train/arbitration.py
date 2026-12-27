"""Train a cost-sensitive selector and compare interventions with one development policy."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from data_pipeline.omni_fetch import checksum
from model_core.arbitration import inputs,select
from model_core.reasoning import Verdict
from model_core.revision import EXTRA_SUPPORT


def prepare(folder,part,revision):
    samples = torch.load(folder/f"arbitration{part}.pt",weights_only=True)
    for question,truth,first,options,x,items in samples:
        answer = first["answer"] or ""
        draft = Verdict("library","cache",answer,(0,len(answer)) if answer else None,
                        1,"draft",first["score"])
        if options and x[:,EXTRA_SUPPORT].bool().any():
            z,old = inputs(question,draft,options,x,items,revision)
            yield truth,draft,options,x,z,old


def fit(data,penalty=2.,witness=True):
    x = pad_sequence([r[4] for r in data],batch_first=True)
    if not witness:
        x[:,:,-6:] = 0
    valid = torch.arange(x.size(1))[None,:]<torch.tensor([len(r[2]) for r in data])[:,None]
    correct = pad_sequence([torch.tensor([normalize(row["answer"])==normalize(a) for row in rows])
                            for a,_,rows,*_ in data],batch_first=True)
    old = pad_sequence([r[5] for r in data],batch_first=True)
    protect = (old & correct).any(1)
    target = torch.where(correct.any(1),1+correct.float().argmax(1),0)
    x,valid,target,protect = (t.cuda() for t in (x,valid,target,protect))
    head = torch.nn.Linear(x.size(-1),1,device="cuda")
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(),lr=.045)
    for _ in range(320):
        scores = head(x).squeeze(-1).masked_fill(~valid,-torch.inf)
        logits = torch.cat((scores.new_zeros(len(x),1),scores),1)
        loss = F.cross_entropy(logits,target,reduction="none")
        cost = (loss*(1+target.ne(0).float()+penalty*protect)).mean()+.0008*head.weight.square().sum()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return dict(coef=head.weight.detach().cpu()[0],bias=head.bias.item(),margin=.15)


def report(data,head):
    result = dict(n=len(data),attempts=0,exact=0,old_exact=0,lost=0,gained=0)
    for a,first,*args in data:
        old = first.render()["answer"]
        value = select(first,*args,head).render()["answer"]
        result["attempts"] += value is not None
        result["exact"] += value==a
        result["old_exact"] += old==a
        result["lost"] += old==a and value!=a
        result["gained"] += old!=a and value==a
    return result


def calibrate(dev,head):
    def utility(pair):
        metrics = report(dev,dict(head,accept=pair[0],keep=pair[1]))
        return (5*metrics["exact"]-metrics["attempts"]-3*metrics["lost"],-metrics["attempts"])
    accept,keep = max([(t/100,k/100) for t in range(15,61,5) for k in (5,10,15,20) if k<=t],key=utility)
    head.update(accept=accept,keep=keep)


def run(folder):
    torch.manual_seed(422)
    torch.set_num_threads(2)
    path = folder/"review.pt"
    state = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    train,dev = [list(prepare(folder,p,state["revision"])) for p in (0,1)]
    print("training groups",len(train),flush=True)
    heads = {}
    for name,penalty,witness in [("protected",2.,True),("no_penalty",0.,True),("no_witness",2.,False)]:
        model = fit(train,penalty,witness)
        calibrate(dev,model)
        heads[name] = model
        print(json.dumps(dict(name=name,dev=report(dev,model),accept=model["accept"],keep=model["keep"])),flush=True)
    state.update(arbitration=heads["protected"],arbitration_from=checksum(path))
    tmp = folder/"selective.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"selective.pt")
    test = list(prepare(folder,2,state["revision"]))
    for name,model in heads.items():
        print(json.dumps(dict(name=name,test=report(test,model))),flush=True)


if __name__=="__main__":
    run(Path("train/runs/private"))
