"""Joint evidence retrieval and entailment with an equal-work state reset control."""
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.meaning_pairs import index


class Meaning(nn.Module):
    def __init__(self, *, grammar=False):
        super().__init__()
        years = torch.zeros(32767)
        for y in range(1600,2101):
            years[index(str(y))] = y
        self.register_buffer("years",years)
        self.embed = nn.Embedding(32767,48,padding_idx=0)
        self.local = nn.Conv1d(56,64,5,padding=2)
        if grammar:
            self.context = nn.Sequential(
                nn.Conv1d(64, 192, 7, padding=3), nn.GELU(),
                nn.Conv1d(192, 64, 7, padding=3),
            )
            # Start with the parent's exact predictions.
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)
        else:
            self.context = None
        self.compare = nn.Linear(64*3+8,64)
        self.seed = nn.Linear(128,64)
        self.read = nn.Linear(64,64)
        self.step = nn.GRUCell(64,64)
        self.rank = nn.Linear(128,1)
        self.classify = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,3))

    def represent(self,x):
        ids,focus = x.long().unbind(1)
        q,d = ids[:,:32],ids[:,32:]
        valid = ids.ne(0)
        same = q[:,:,None].eq(d[:,None,:]) & q.ne(0)[:,:,None]
        qpos = torch.arange(1,33,device=x.device)/q.ne(0).sum(1,keepdim=True).clamp_min(1)
        dpos = torch.arange(1,65,device=x.device)/d.ne(0).sum(1,keepdim=True).clamp_min(1)
        pos = torch.cat((qpos,dpos),1)
        where = torch.cat(((same*dpos[:,None,:]).amax(2),(same*qpos[:,:,None]).amax(1)),1)
        years = self.years[ids]
        earliest = years.masked_fill(years.eq(0),9999).amin(1,keepdim=True)
        segment = torch.arange(96,device=x.device)[None,:].ge(32).expand_as(ids)
        features = torch.stack((pos,where,where.gt(0),focus,segment,years.gt(0),
                                years.eq(earliest),years.gt(earliest)),2).float()*valid[:,:,None]
        emb = F.dropout(self.embed(ids),.18,self.training)
        z = F.gelu(self.local(torch.cat((emb,features),2).transpose(1,2)).transpose(1,2))
        if self.context is not None:
            tokens = z.masked_fill(~valid.unsqueeze(2), 0).transpose(1, 2)
            z = z + self.context(tokens).transpose(1, 2)
        question,body = z[:,:32],z[:,32:]
        sim = body@question.transpose(1,2)/8+same.transpose(1,2).float()*3
        attention = sim.masked_fill(q.eq(0)[:,None,:],-1e4).softmax(2)
        aligned = attention@question
        memory = self.compare(torch.cat([body,aligned,(body-aligned).abs(),features[:,32:]],2)).tanh()
        mask = d.eq(0)
        summary = memory.masked_fill(mask[:,:,None],-1e4).amax(1)
        request = question.masked_fill(q.eq(0)[:,:,None],-1e4).amax(1)
        state = self.seed(torch.cat([request,summary],1)).tanh()
        return memory,mask,summary,state

    def reason(self,encoded,rounds=3,reset=False,*,return_state=False):
        if rounds not in (1,2,3):
            raise ValueError("Expected one to three passes")
        memory,mask,summary,initial = encoded
        state = initial
        for _ in range(rounds):
            previous = initial if reset else state
            weights = (memory@self.read(previous).unsqueeze(2)).squeeze(2)
            weights = weights.masked_fill(mask,-1e4).softmax(1)
            state = self.step((weights[:,None]@memory).squeeze(1),previous)
        joint = torch.cat([state,summary],1)
        if return_state:
            return joint
        return self.rank(joint).squeeze(1),self.classify(joint)

    def forward(self,x,rounds=3,reset=False):
        return self.reason(self.represent(x),rounds,reset)


def objective(rank,logits,labels,groups):
    """Compare each positive against the negatives sharing the same prompt."""
    pairs = groups[:,None].eq(groups[None,:]) & labels.eq(0)[:,None] & labels.ne(0)[None,:]
    loss = F.softplus(rank[None,:]-rank[:,None])
    contrast = (pairs*loss).sum()/pairs.sum().clamp_min(1)
    support = F.binary_cross_entropy_with_logits(rank,labels.eq(0).float())
    return F.cross_entropy(logits,labels)+.4*support+.5*contrast
