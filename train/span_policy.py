"""Optimize the reader's joint span choices with verifiable rewards."""
import json
from pathlib import Path
import random

import torch
from torch.distributions import Categorical

from model_core.reader import Reader, batch
from train.reader import corpus, evaluate


def reward(pair, truth):
    start, end = pair.unbind(1)
    lo, hi = truth.unbind(1)
    overlap = (torch.minimum(end,hi)-torch.maximum(start,lo)+1).clamp_min(0)
    f1 = 2*overlap/(end-start+hi-lo+2)
    return .5*f1 + .5*pair.eq(truth).all(1).float()


def objective(logits, truth):
    n = logits.size(-1)
    pos = torch.arange(n, device=logits.device)
    widths = pos[None,:]-pos[:,None]
    joint = logits[:,0,:,None]+logits[:,1,None,:]
    joint = joint.masked_fill((widths<0) | (widths>=32), -torch.inf).flatten(1)
    policy = Categorical(logits=joint)
    sample = policy.sample()
    greedy = joint.argmax(1)
    def score(ix):
        return reward(torch.stack((ix//n,ix%n),1),truth)
    gain = score(sample)-score(greedy)
    teacher = truth[:,0]*n+truth[:,1]
    return -(policy.log_prob(sample)*gain + .2*policy.log_prob(teacher)).mean()


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(58)
    rng = random.Random(58)
    folder = root/"recovery"
    train_rows,dev,test = corpus(root)
    model = Reader().cuda()
    model.load_state_dict(torch.load(folder/"reader.pt",weights_only=True))
    before = evaluate(model,dev,"cuda")
    print(json.dumps(dict(before=before)),flush=True)
    # Restrict updates to the recurrent workspace and the decision layers.
    for block in (model.embed,model.passage,model.question):
        block.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0004)
    best = before["adaptive"]
    selected = None
    for epoch in range(2):
        rng.shuffle(train_rows)
        # Policy and baseline see identical features with dropout disabled.
        for i in range(0,len(train_rows),64):
            rows = train_rows[i:i+64]
            targets = torch.tensor([r[2] for r in rows],device="cuda")
            history = model(*batch(rows,"cuda"))
            loss = objective(history[rng.randrange(1,4)],targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        report = evaluate(model,dev,"cuda")
        print(json.dumps(dict(epoch=epoch+1,dev=report)),flush=True)
        if report["adaptive"]>best:
            selected = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            best = report["adaptive"]
    if selected is not None:
        model.load_state_dict(selected)
        torch.save(selected,folder/"span_policy.pt")
        print(json.dumps(dict(test=evaluate(model,test,"cuda"))))


if __name__=="__main__":
    train(Path("train/runs"))
