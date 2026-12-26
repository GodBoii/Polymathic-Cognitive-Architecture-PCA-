"""Fine-tune the complete differentiable answer path, select on development only."""
import json
from pathlib import Path
import random
import re

import sentencepiece as spm
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from model_core.joint import JointPCA
from model_core.reader import batch, features
from model_core.workspace import decision
from train.workspace import examples


def matches(text,answer,tokens):
    starts = {t.start():i for i,t in enumerate(tokens)}
    ends = {t.end():i for i,t in enumerate(tokens)}
    for m in re.finditer(re.escape(answer),text):
        i,j = starts.get(m.start()),ends.get(m.end())
        if i is not None and j is not None and 0<=j-i<32:
            yield 32*i+j-i


def prepare(rows,sp,device):
    items = [features(p,q) for p,q,_ in rows]
    x,q = batch(items,device)
    prompts = [torch.tensor(sp.encode("Question: "+s+"\nAnswer:",add_bos=True)) for _,s,_ in rows]
    prompt = pad_sequence(prompts,batch_first=True,padding_value=3).to(device)
    gold = torch.zeros((len(rows),x.size(1)*32),dtype=torch.bool)
    for i,((text,_,answer),(_,_,tokens)) in enumerate(zip(rows,items)):
        if answer:
            gold[i,list(matches(text,answer,tokens))] = True
    return x,q,prompt,gold.to(device),torch.tensor([bool(r[2]) for r in rows],device=device)


def marginal(scores,target):
    valid = target.any(1)
    log_mass = torch.logsumexp(scores.masked_fill(~target,-1e6),1)
    return ((torch.logsumexp(scores,1)-log_mass)*valid).sum()/valid.sum().clamp_min(1)


def shortlist(gold,pairs,valid):
    pos = pairs[:,:,0]*32 + pairs[:,:,1]-pairs[:,:,0]
    return gold.gather(1,pos)&valid


def objective(outputs,gold,positive):
    trace,pairs,dense,valid = outputs
    rank,check,related = trace[-1]
    target = shortlist(gold,pairs,valid)
    verify = F.binary_cross_entropy_with_logits(check,target.float(),reduction="none")
    check_loss = (verify*valid).sum()/valid.sum()+verify[:,0].mean()
    return (marginal(dense.flatten(1),gold)+.5*marginal(rank,target)+.4*check_loss+
            .45*F.binary_cross_entropy_with_logits(related,positive.float()))


def mix(rows,start,size,negative_count):
    chunk = rows[start:start+size]
    for i,(_,q,a) in enumerate(chunk[:negative_count]):
        p = rows[(start+i+len(rows)//2)%len(rows)][0]
        if a.casefold() not in p.casefold():
            chunk.append((p,q,None))
    return chunk


@torch.no_grad()
def evaluate(model,rows,sp,threshold=None):
    model.eval()
    records = []
    for start in range(0,len(rows),32):
        chunk = mix(rows,start,32,32)
        x,q,p,gold,pos = prepare(chunk,sp,"cuda")
        trace,pairs,_,valid = model.analyze(x,q,p)
        targets = shortlist(gold,pairs,valid)
        winner,confidence = decision(trace)
        hit = targets.gather(1,winner[:,None]).flatten()
        records.append(torch.stack((pos,targets.any(1),targets[:,0],hit,confidence),1))
    pos,available,first,hit,confidence = torch.cat(records).T
    pos,hit = pos.bool(),hit.bool()
    if threshold is None:
        grid = torch.arange(1,101,device="cuda")/100
        accepted = confidence[:,None]>=grid
        correct = (accepted & hit[:,None]).sum(0)
        violation = accepted[~pos].float().mean(0)>.02
        threshold = float(grid[correct.masked_fill(violation,-1).argmax()])
    keep = confidence>=threshold
    return dict(n=int(pos.sum()),neg=int((~pos).sum()),oracle=int(available.sum()),first=int(first.sum()),
                ranked=int(hit.sum()),correct=int((hit&keep).sum()),accepted=int((keep&pos).sum()),
                false_accept=int((keep&~pos).sum()),threshold=threshold)


def train(root):
    torch.manual_seed(106)
    torch.set_num_threads(2)
    rng = random.Random(82)
    state = torch.load(root/"integrated/model.pt",map_location="cpu",weights_only=True)
    model = JointPCA(**state["config"])
    missing,extra = model.load_state_dict(state["model"],strict=False)
    if extra or any(not k.startswith("energy.") for k in missing):
        raise ValueError("Unexpected parent weights")
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    train_rows,dev,test = examples(root,sp)
    for rows in (dev,test):
        random.Random(82).shuffle(rows)
    model.cuda()
    groups = [dict(params=m.parameters(),lr=lr) for m,lr in [
        (model.energy,.002),(model.reader,.00018),(model.workspace,.00015),
        (model.recall,.000025),(model.core,.000002)]]
    opt = torch.optim.AdamW(groups,fused=True)
    folder = root/"joint"
    folder.mkdir(exist_ok=True)
    best = -1
    for epoch in range(3):
        rng.shuffle(train_rows)
        model.train()
        model.core.eval()
        for step,i in enumerate(range(0,len(train_rows),48)):
            x,q,p,gold,pos = prepare(mix(train_rows,i,48,12),sp,"cuda")
            opt.zero_grad(set_to_none=True)
            cost = objective(model.analyze(x,q,p),gold,pos)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if not step:
                print(json.dumps(dict(gradient={name:float(sum(v.grad.square().sum() for v in m.parameters()
                      if v.grad is not None).sqrt()) for name,m in model.named_children()
                      if name in ("core","reader","workspace","recall","energy")})),flush=True)
            opt.step()
            if step%200==0:
                print(epoch,step,cost.item(),torch.cuda.max_memory_allocated()//2**20,flush=True)
        scores = evaluate(model,dev,sp)
        print(json.dumps(dict(epoch=epoch+1,dev=scores)),flush=True)
        if scores["correct"]>best:
            best = scores["correct"]
            model.threshold.fill_(scores["threshold"])
            artifact = dict(config=state["config"],model=model.state_dict(),version=2,
                            tokenizer=state["tokenizer"],evidence=state["evidence"])
            torch.save(artifact,folder/"model.tmp")
            (folder/"model.tmp").replace(folder/"model.pt")
    model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True)["model"])
    print(json.dumps(dict(test=evaluate(model,test,sp,model.threshold.item()))))


if __name__=="__main__":
    train(Path("train/runs"))
