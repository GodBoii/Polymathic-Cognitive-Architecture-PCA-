"""Setwise candidate updates with parameter sharing across reasoning passes."""
import torch
from torch import nn


class LoopRank(nn.Module):
    def __init__(self,features,width=64):
        super().__init__()
        self.input = nn.Linear(features,width)
        self.null = nn.Parameter(torch.zeros(1,1,width))
        self.middle = nn.TransformerEncoderLayer(width,4,width*2,.1,batch_first=True,norm_first=True)
        self.gate = nn.Linear(width,1)
        self.output = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,x,valid,prior,rounds):
        if not 1<=rounds<=6 or valid.shape!=x.shape[:2] or prior.shape!=valid.shape:
            raise ValueError("Check loop depth and candidate shapes")
        state = torch.cat((self.null.expand(len(x),1,-1),self.input(x)),1)
        padding = nn.functional.pad(~valid,(1,0),value=False)
        history = []
        for _ in range(rounds):
            proposal = self.middle(state,src_key_padding_mask=padding)
            state = torch.lerp(state,proposal,self.gate(state).sigmoid())
            delta = self.output(state).squeeze(-1)
            scores = prior+delta[:,1:]-delta[:,:1]
            history.append(scores.masked_fill(~valid,-torch.inf))
        return history
