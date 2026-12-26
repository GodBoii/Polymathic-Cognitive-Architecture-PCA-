"""Train and validate the integrated decision workspace over frozen sensory modules."""
import json
from pathlib import Path
import random

import numpy as np
import sentencepiece as spm
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.omni_fetch import checksum
from model_core.reader import batch, features
from model_core.workspace import IntegratedPCA, decision


def assemble(root):
    folder = root/"recovery"
    path = root/"continual/latest.pt"
    state = torch.load(path,map_location="cpu",weights_only=True)
    meta = state["meta"]
    config = {k:meta[k] for k in ("width","layers")}
    model = IntegratedPCA(**config)
    model.core.load_state_dict(state["model"])
    del state
    for module,name in [(model.reader,"span_policy"),(model.recall,"recall"),(model.pilot,"pilot")]:
        module.load_state_dict(torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True))
    media = torch.load(folder/"media.pt",map_location="cpu",weights_only=True)
    if media["parent"]!=checksum(path) or checksum(root/"knowledge/examples.npz")!=meta["knowledge"]:
        raise ValueError("Parent or learning data changed")
    model.image.load_state_dict(media["heads"]["scene"])
    model.eval().requires_grad_(False)
    model.workspace.requires_grad_(True)
    return model,config


def examples(root,sp):
    with np.load(root/"knowledge/examples.npz") as data:
        ix = np.flatnonzero(data["language"]=="reading")
        ids,starts,parts = [data[k][ix] for k in ("ids","starts","split")]
    groups = [[],[],[]]
    for row,start,part in zip(ids,starts,parts):
        seq = row.tolist()
        passage,q = sp.decode(seq[:start]).removeprefix("Context: ").rsplit(" Question: ",1)
        answer = sp.decode(seq[start:seq.index(2)])
        groups[part].append((passage,q.removesuffix(" Answer:"),answer))
    return groups


@torch.no_grad()
def cache(model,sp,rows,device):
    chunks = []
    for start in range(0,len(rows),48):
        chunk = rows[start:start+48]
        # Keep original prompts. Pair with an unrelated passage for negative controls.
        mixed = [(p,q,a,True) for p,q,a in chunk]
        for i,(_,q,a) in enumerate(chunk):
            p = rows[(start+i+len(rows)//2)%len(rows)][0]
            if a.casefold() not in p.casefold():
                mixed.append((p,q,a,False))
        items = [features(p,q) for p,q,_,_ in mixed]
        x,q = batch(items,device)
        prompts = [torch.tensor(sp.encode("Question: "+s+"\nAnswer:",add_bos=True))
                   for _,s,_,_ in mixed]
        prompt = pad_sequence(prompts,batch_first=True,padding_value=3).to(device)
        inputs,pairs = model.inspect(x,q,prompt)
        labels = []
        for item,(p,_,answer,positive),indices in zip(items,mixed,pairs.tolist()):
            tokens = item[2]
            labels.append([positive and p[tokens[a].start():tokens[b].end()] == answer
                           for a,b in indices])
        chunks.append((*inputs,torch.tensor(labels,device=device)&inputs[1],
                       torch.tensor([v[3] for v in mixed],device=device)))
    return tuple(torch.cat(x) for x in zip(*chunks))


def loss(history,valid,target,positive):
    scores,check,relation = history[-1]
    hit = target.any(1)
    best = target.float().argmax(1)
    rank = (F.cross_entropy(scores,best,reduction="none")*hit).sum()/hit.sum().clamp_min(1)
    binary = F.binary_cross_entropy_with_logits(check,target.float(),reduction="none")
    verify = (binary*valid).sum()/valid.sum() + binary[:,0].mean()
    return rank + verify + F.binary_cross_entropy_with_logits(relation,positive.float())


@torch.no_grad()
def evaluate(head,data,threshold=None,rounds=3,shuffle=False):
    *inputs,y,pos = data
    head.eval()
    if shuffle:
        inputs[2:] = [x.roll(1,0) for x in inputs[2:]]
    winner,confidence = decision(head(*inputs,rounds=rounds))
    correct = y.gather(1,winner[:,None]).flatten()
    if threshold is None:
        grid = torch.arange(1,100,device=pos.device)/100
        accepted = confidence[:,None]>=grid
        # Pick the most correct answers while limiting unsupported accepts to 2%.
        hits = (accepted & correct[:,None]).sum(0)
        violations = accepted[~pos].float().mean(0)>.02
        threshold = float(grid[hits.masked_fill(violations,-1).argmax()]) if not violations.all() else 1.
    keep = confidence>=threshold
    return dict(n=int(pos.sum()),negative=int((~pos).sum()),top1=int(y[:,0].sum()),
                oracle=int(y.any(1).sum()),ranked=int(correct.sum()),accepted=int((pos&keep).sum()),
                correct=int((correct&keep).sum()),false_accept=int((keep&~pos).sum()),threshold=threshold)


def train(root):
    torch.manual_seed(82)
    torch.set_num_threads(2)
    model,config = assemble(root)
    model.cuda()
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    groups = examples(root,sp)
    for group in groups:
        random.Random(82).shuffle(group)
    print("Preparing frozen representations",flush=True)
    dev = cache(model,sp,groups[1],"cuda")
    print("Development ready",flush=True)
    training = cache(model,sp,groups[0],"cuda")
    head = model.workspace
    opt = torch.optim.AdamW(head.parameters(),lr=.002)
    best = -1
    for epoch in range(10):
        head.train()
        for ix in torch.randperm(len(training[0]),device="cuda").split(256):
            *inputs,y,pos = [v[ix] for v in training]
            opt.zero_grad(set_to_none=True)
            aligned = head(*inputs)
            cost = loss(aligned,inputs[1],y,pos)
            # Challenge the workspace with real spans and a different question.
            # Only compare positive rows, avoiding duplicate paired negatives.
            if int(pos.sum()) > 1:
                wrong = head(inputs[0][pos],inputs[1][pos],
                             *(v[pos].roll(1,0) for v in inputs[2:]))
                cost += .4*F.softplus(wrong[-1][2]).mean()
            cost.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        scores = evaluate(head,dev)
        print(json.dumps(dict(epoch=epoch+1,dev=scores)),flush=True)
        if scores["correct"]>best:
            best = scores["correct"]
            selected = {k:v.detach().clone() for k,v in head.state_dict().items()}
            threshold = scores["threshold"]
    head.load_state_dict(selected)
    model.threshold.fill_(threshold)
    del training
    test = cache(model,sp,groups[2],"cuda")
    print(json.dumps(dict(test=evaluate(head,test,threshold),one=evaluate(head,test,threshold,1),
                          swapped=evaluate(head,test,threshold,shuffle=True))),flush=True)
    folder = root/"integrated"
    folder.mkdir(exist_ok=True)
    artifact = dict(config=config,model=model.cpu().state_dict(),tokenizer=sp.serialized_model_proto(),
                    evidence=checksum(root/"recovery/evidence.sqlite"),version=1)
    torch.save(artifact,folder/"model.tmp")
    (folder/"model.tmp").replace(folder/"model.pt")


if __name__=="__main__":
    train(Path("train/runs"))
