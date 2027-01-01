"""One parameter tree with recurrent evidence selection before rendering."""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.continual import Continual
from model_core.reader import Reader
from model_core.recall import Recall
from train.landing import Pilot
from train.media_residual import Correction


def proposals(history, x, q, values, count=8, adjustment=None):
    """Form bounded span candidates without converting any of them into text."""
    b,n = x.shape[:2]
    device = x.device
    scores = torch.stack([h.log_softmax(-1) for h in history],1)
    start = torch.arange(n,device=device)[:,None]
    end = start + torch.arange(32,device=device)
    joint = scores[:,-1,0,:,None] + scores[:,-1,1,end.clamp_max(n-1)]
    if adjustment is not None:
        joint = joint + adjustment
    joint = joint.masked_fill(end>=n,-1e5)
    best,ix = joint.flatten(1).topk(count)
    valid = best > -1e3
    a = ix//32
    z = (a+ix%32).clamp_max(n-1)
    row = torch.arange(b,device=device)[:,None]
    support = torch.stack([s[row,0,a]+s[row,1,z] for s in scores.unbind(1)],2)
    important = q.ne(0)
    matches = (x[:,:,0,None]==q[:,None]) & important[:,None]
    matched = matches.any(1)
    coverage = matched.sum(1)/important.sum(1).clamp_min(1)
    long_matches = (matches & (x[:,:,6,None]>=4)).any(1).sum(1)
    local = F.avg_pool1d(x[:,:,1].float().unsqueeze(1),13,1,6).squeeze(1)
    stats = torch.stack(((z-a)/10, local[row,a], local[row,z], coverage[:,None].expand_as(a),
                         long_matches[:,None].expand_as(a)/4, (best-best[:,:1]).clamp_min(-20)),2)
    features = torch.cat((values[row,a],values[row,z], support.clamp_min(-30),stats),-1)
    output = features,valid,torch.stack((a,z),-1)
    return output if adjustment is None else (*output,joint,best)


class Deliberation(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.pca = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48))
        self.seed = nn.Sequential(nn.Linear(96+128+48,128),nn.Tanh())
        self.keys = nn.Sequential(nn.Linear(266,128),nn.GELU(),nn.Dropout(.15))
        self.refine = nn.GRUCell(128,128)
        self.rank = nn.Linear(128,1)
        self.check = nn.Sequential(nn.Linear(266+128,96),nn.GELU(),nn.Linear(96,1))
        self.related = nn.Linear(128,1)
        self.binding = nn.Linear(128,128,bias=False)

    def forward(self,features,valid,question,recall,latent,rounds=3,adaptive=False,language=None):
        if not 1 <= rounds <= 6:
            raise ValueError("Expected one to six workspace rounds")
        state = self.seed(torch.cat((question,recall,self.pca(latent)),-1))
        query = state
        keys = self.keys(features)
        if language is not None:
            keys = keys + language[..., :128]
        history = []
        for _ in range(rounds):
            logits = self.rank(torch.tanh(keys+state[:,None])).squeeze(-1)
            if language is not None:
                logits = logits + language[..., 128]
            logits = logits.masked_fill(~valid,-1e4)
            chosen = (logits.softmax(1)[:,None] @ keys).squeeze(1)
            state = self.refine(chosen,state) + .25*query
            check = self.check(torch.cat((features,state[:,None].expand_as(keys)),2)).squeeze(-1)
            if language is not None:
                check = check + language[..., 129]
            alignment = (self.binding(chosen)*query).sum(1)/8
            history.append((logits,check,self.related(state).squeeze(-1)+alignment))
            if adaptive and len(history)==2:
                first,previous = decision(history[:1])
                second,current = decision(history)
                stable = (first==second) & ((current-previous).abs()<.02)
                decisive = (current>.90) | (current<.01)
                if (stable & decisive).all():
                    break
        return history


class IntegratedPCA(nn.Module):
    def __init__(self,width,layers):
        super().__init__()
        self.core = Continual(width,layers)
        self.reader = Reader()
        self.recall = Recall()
        self.pilot = Pilot()
        self.image = Correction(width,"scene")
        self.workspace = Deliberation(width)
        self.register_buffer("threshold",torch.tensor(.5))

    def inspect(self,x,q,prompt):
        history,values,question = self.reader.inspect_passage(x,q)
        features,valid,indices = proposals(history,x,q,values)
        recall = self.recall.think(prompt)[0]
        latent = (self.core.question_memory(prompt)-self.core.latent_seed).mean(1)
        return (features,valid,question,recall,latent),indices

    def forward(self,x,q,prompt,rounds=3,adaptive=False,*,texts=None):
        inputs,indices = self.inspect(x,q,prompt)
        return self.workspace(*inputs,rounds=rounds,adaptive=adaptive),indices


def decision(history,power=1.):
    logits,check,related = history[-1]
    row = torch.arange(len(logits), device=logits.device)
    winner = logits.argmax(1)
    confidence = check[row,winner].sigmoid().pow(power)*related.sigmoid()
    return winner,confidence
