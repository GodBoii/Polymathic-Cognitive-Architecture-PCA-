"""Train all eligible answer spans and let verification change the winner."""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.workspace import IntegratedPCA, proposals


class SpanEnergy(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(128+96+6,96), nn.GELU(), nn.Dropout(.15))
        self.start = nn.Linear(96,32)
        self.end = nn.Linear(96,32)
        self.length = nn.Linear(96,32)
        self.boundary = nn.Linear(96,2)
        for layer in (self.end,self.length,self.boundary):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, values, question, x):
        n = values.size(1)
        context = question[:,None].expand(-1,n,-1)
        h = self.edge(torch.cat((values,context,x[:,:,1:].float()),-1))
        # Compute the diagonal band only, in start by length order.
        ends = F.pad(self.end(h),(0,0,0,31)).unfold(1,32,1)
        interaction = (self.start(h).unsqueeze(-1)*ends).sum(2)/32**.5
        left,right = self.boundary(h).unbind(-1)
        return interaction + self.length(h) + left.unsqueeze(-1) + F.pad(right,(0,31)).unfold(1,32,1)


class JointPCA(IntegratedPCA):
    def __init__(self,width,layers):
        super().__init__(width,layers)
        self.energy = SpanEnergy()
        self.fusion = (.35,.2)

    def analyze(self,x,q,prompt,rounds=3,adaptive=False,*,texts=None):
        history,values,question = self.reader.inspect_passage(x,q)
        residual = self.energy(values,question,x)
        features,valid,pairs,dense,best = proposals(history,x,q,values,32,residual)
        recall = self.recall.think(prompt)[0]
        latent = (self.core.question_memory(prompt)-self.core.latent_seed).mean(1)
        bridge = getattr(self.workspace, "language", None)
        signal = bridge(texts, pairs) if bridge is not None else None
        trace = self.workspace(features,valid,question,recall,latent,rounds=rounds,adaptive=adaptive,language=signal)
        # The verifier used to decide only whether to emit the top-ranked answer.
        alpha,beta = self.fusion
        fused = [(alpha*rank + (1-alpha)*best + beta*F.logsigmoid(check),check,related)
                 for rank,check,related in trace]
        return fused,pairs,dense,valid

    def forward(self,x,q,prompt,rounds=3,adaptive=False,*,texts=None):
        trace,pairs,_,_ = self.analyze(x,q,prompt,rounds,adaptive,texts=texts)
        return trace,pairs
