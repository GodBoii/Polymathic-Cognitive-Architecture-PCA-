"""Reuse the actual PCA encoder's interior blocks between input and program readout."""
import torch
from torch import nn


class MiddleLoop(nn.Module):
    """A shared bottleneck learns how to reuse frozen Transformer blocks."""
    def __init__(self,width,vocab,classes,slots=4):
        super().__init__()
        self.slots = slots
        self.words = nn.Embedding(vocab,width,padding_idx=0)
        self.queries = nn.Parameter(torch.randn(slots,width)*.2)
        self.positions = nn.Parameter(torch.randn(40,width)*.1)
        self.norm = nn.LayerNorm(width)
        self.adapter = nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,width))
        self.gate = nn.Linear(width,1)
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,classes))
        nn.init.normal_(self.words.weight,std=.2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,blocks,ids,mode="gated",rounds=3,adaptive=False):
        if len(blocks)<3 or mode not in ("direct","residual","gated") or not 1<=rounds<=6:
            raise ValueError("Invalid loop mode, depth or encoder")
        if ids.ndim!=2 or ids.size(1)+self.slots>len(self.positions) or not ids.size(1):
            raise ValueError("Invalid program input length")
        if adaptive and (self.training or len(ids)!=1):
            raise ValueError("Adaptive stopping requires single-example evaluation")
        tokens = torch.cat((self.queries.expand(len(ids),-1,-1),self.words(ids)),1)
        mask = nn.functional.pad(ids.eq(0),(self.slots,0),value=False)
        state = blocks[0](tokens+self.positions[:tokens.size(1)],key_padding_mask=mask)
        anchor = state
        trace = []
        for step in range(rounds):
            proposal = state
            for i in range(1,len(blocks)-1):
                proposal = blocks[i](proposal,key_padding_mask=mask)
            proposal = self.norm(proposal)
            proposal = proposal+self.adapter(proposal)
            if mode=="direct":
                state = proposal
            elif mode=="residual":
                state = .5*state+.5*proposal
            else:
                state = torch.lerp(state,proposal,self.gate(proposal).sigmoid())+.1*anchor
            if self.training or adaptive or step==rounds-1:
                final = blocks[-1](state,key_padding_mask=mask)
                trace.append(self.readout(final[:,:self.slots]))
            if adaptive and step and torch.equal(trace[-1].argmax(-1),trace[-2].argmax(-1)):
                if trace[-1].softmax(-1).amax(-1).amin().item()>=.95:
                    break
        return trace
