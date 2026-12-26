"""Train one cross-modal matcher, without backpropagating into the selected QA network."""
import json
import random

import torch
from torch.nn import functional as F

from data_pipeline.omni_batches import Corpus
from model_core.grounded_media import LABELS,MediaMatch,observe,queries


@torch.no_grad()
def encode(core,corpus,kind,indices,rng):
    rows = []
    for offset in range(0,len(indices),16):
        ix = indices[offset:offset+16]
        x,y,_ = corpus.batch("scene" if kind=="image" else kind,len(ix),rng,"cuda",test=True,selected=ix)
        states,base = observe(core,kind,x)
        if kind=="image":
            target = F.one_hot(y[:,:,0].long(),81).amax(1)[:,1:].float()
        else:
            target = F.one_hot(y.long(),10).float()
        rows.append((states,base,target))
    return [torch.cat(group) for group in zip(*rows)]


def hits(scores,target):
    return int(target.gather(1,scores.argmax(1,keepdim=True)).sum())


def fit(model,sp,root):
    torch.manual_seed(192)
    rng = random.Random(192)
    data = Corpus(root/"omni-data",[],count=10,replay=False)
    model.eval().requires_grad_(False)
    matcher = MediaMatch(model.core.pieces.embedding_dim).cuda()
    banks = {k:queries(model,sp,k) for k in LABELS}
    train = {}
    test = {}
    for kind in LABELS:
        learn,held = data.indices["scene" if kind=="image" else kind]
        if kind=="image":
            learn = rng.sample(learn,1600)
            held = [i for i in held if i[0]>=8][1::2]
        train[kind] = encode(model.core,data,kind,learn,rng)
        test[kind] = encode(model.core,data,kind,held,rng)
    opt = torch.optim.AdamW(matcher.parameters(),lr=.001)
    for step in range(600):
        kind = list(LABELS)[step%3]
        states,_,target = train[kind]
        ix = torch.randint(len(states),(64,),device="cuda")
        labels = target[ix]
        score = matcher(kind,states[ix],banks[kind])
        cost = F.cross_entropy(score,labels/labels.sum(1,keepdim=True).clamp_min(1))
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(matcher.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    matcher.eval()
    with torch.no_grad():
        for kind,(states,base,y) in test.items():
            logits = matcher(kind,states,banks[kind])
            agreement = logits.argmax(1)==base.argmax(1)
            print(json.dumps(dict(kind=kind,n=len(y),base=hits(base,y),match=hits(logits,y),
                                  shifted=hits(logits.roll(1,1),y),agreed=int(agreement.sum()),
                                  agreed_correct=hits(logits[agreement],y[agreement]))),flush=True)
    return matcher.cpu().state_dict()
