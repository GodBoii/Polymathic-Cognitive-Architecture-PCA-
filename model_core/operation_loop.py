"""Shared middle-block recurrence with stage-specific adapters, supervision and exits."""
import torch
from torch import nn


class OperationLoop(nn.Module):
    def __init__(self,width,features=21):
        super().__init__()
        self.project = nn.Linear(features,width)
        self.tags = nn.Parameter(torch.randn(4,width)*.1)
        self.adapters = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,32),
                                                    nn.GELU(),nn.Linear(32,width)) for _ in range(4))
        self.outputs = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3)) for _ in range(4))
        self.norm = nn.LayerNorm(width)

    def step(self,blocks,index,features,memory=None):
        if not 0<=index<4 or len(blocks)<3 or (memory is None)!=(index==0):
            raise ValueError("Invalid operation or initial memory")
        token = self.project(features)+self.tags[index]
        state = token[:,None] if memory is None else torch.cat((memory,token[:,None]),1)
        if state.size(1)!=index+1:
            raise ValueError("Expected one memory token per completed operation")
        proposal = state
        for i in range(1,len(blocks)-1):
            proposal = blocks[i](proposal,key_padding_mask=None)
        mixed = .5*state+.5*self.norm(proposal)
        memory = mixed+self.adapters[index](mixed)
        return self.outputs[index](memory[:,-1]),memory

    def forward(self,blocks,x):
        memory = None
        outputs = []
        for i in range(4):
            scores,memory = self.step(blocks,i,x[:,min(i,2)],memory)
            outputs.append(scores)
        return torch.stack(outputs,1)
