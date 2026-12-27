"""Train on answerable, unsupported and deliberately stripped candidate sets."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.evidence import normalize
from model_core.abstention import candidates,decide
from train.competition import merged


def prepare(folder,part,models):
    expanded = torch.load(folder/f"archive{part}.pt",weights_only=True)
    for (q,a,base),(question,truth,extra) in zip(merged(folder,part),expanded,strict=True):
        if (q,a)!=(question,truth):
            raise ValueError("Candidate sets refer to different questions")
        rows,x = candidates(q,base+extra,models)
        yield a,rows,x


def objective(logits,valid,hits,removal=.35):
    # For answerable groups remove the correct spans and teach the null outcome too.
    empty = logits.new_zeros(len(logits),1)
    scores = logits.masked_fill(~valid,-torch.inf)
    labels = hits.float().argmax(1)
    present = hits.any(1)
    target = torch.where(present,labels+1,0)
    normal = F.cross_entropy(torch.cat((empty,scores),1),target,reduction="none")
    missing = torch.logsumexp(torch.cat((empty,scores.masked_fill(hits,-torch.inf)),1),1)
    return (normal*(1+present.float())+removal*missing*present).mean()


def fit(data,removal=.35):
    tensors,targets = [],[]
    for truth,rows,x in data:
        if rows:
            tensors.append(x)
            targets.append(torch.tensor([normalize(r["answer"])==normalize(truth) for r in rows]))
    x = pad_sequence(tensors,batch_first=True).cuda()
    valid = torch.arange(x.size(1))[None,:]<torch.tensor(list(map(len,tensors)))[:,None]
    hits = pad_sequence(targets,batch_first=True).cuda()
    if not hits.any() or hits.any(1).all():
        raise ValueError("Need answerable and unsupported questions")
    print(json.dumps(dict(groups=len(tensors),answerable=int(hits.any(1).sum()))),flush=True)
    valid = valid.cuda()
    head = torch.nn.Linear(x.size(-1),1,device="cuda")
    opt = torch.optim.AdamW(head.parameters(),lr=.06)
    for _ in range(400):
        loss = objective(head(x).squeeze(-1),valid,hits,removal)+.0005*head.weight.square().sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return dict(coef=head.weight.detach().cpu()[0],bias=head.bias.item(),threshold=0.)


def metrics(data,model):
    attempts = []
    removed = []
    for truth,rows,x in data:
        answer = decide(rows,x,model)
        if answer.bounds:
            attempts.append((answer.score,answer.render()["answer"]==truth))
        keep = [normalize(r["answer"])!=normalize(truth) for r in rows]
        if not all(keep):
            subset = [r for r,v in zip(rows,keep) if v]
            stripped = decide(subset,x[keep],model)
            removed.append(stripped.score if stripped.bounds else -1.)
    return attempts,removed


def calibrate(attempts,len_dev):
    # Optimize precision-weighted F0.2 on development. Ties favor fewer guesses.
    def score(t):
        hits = [ok for value,ok in attempts if value>=t]
        return (sum(hits)/(.04*len_dev+len(hits)),-len(hits))
    return max([i/100 for i in range(1,101)],key=score)


def run(root,ablate=False):
    torch.set_num_threads(2)
    torch.manual_seed(156)
    folder = root/"private"
    competition = torch.load(folder/"competition.pt",weights_only=True)
    model = fit(prepare(folder,0,competition),0. if ablate else .35)
    for part in (1,2):
        rows = list(prepare(folder,part,competition))
        attempts,removed = metrics(rows,dict(model,threshold=0.))
        if part==1:
            model["threshold"] = calibrate(attempts,len(rows))
            if not ablate:
                torch.save(model,folder/"abstain.pt")
        hits = [ok for value,ok in attempts if value>=model["threshold"]]
        print(json.dumps(dict(part=part,n=len(rows),threshold=model["threshold"],emitted=len(hits),
                              exact=sum(hits),stripped=len(removed),
                              false_after_removal=sum(s>=model["threshold"] for s in removed))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablate",action="store_true",help="Skip removal loss and leave the saved model intact")
    run(Path("train/runs"),parser.parse_args().ablate)
