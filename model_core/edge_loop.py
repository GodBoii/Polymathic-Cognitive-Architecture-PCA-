"""Tied differentiable transitions over local evidence graphs with an absorbing unknown node."""
import torch
from torch import nn
from torch.nn import functional as F


class EdgeLoop(nn.Module):
    def __init__(self,relations,width=32):
        super().__init__()
        self.query = nn.Embedding(relations,width)
        self.key = nn.Embedding(relations,width)
        self.unknown = nn.Parameter(torch.zeros(()))

    def forward(self,start,program,edges,size):
        """Node zero denotes missing evidence. Relation zero preserves the frontier."""
        if not 1<=program.size(1)<=6 or edges.ndim!=3 or edges.size(-1)!=3 or size<2:
            raise ValueError("Expected one to six relations and triples")
        source,kind,target = edges.unbind(-1)
        frontier = F.one_hot(start,size).float()
        keys = self.key(kind)
        nodes = torch.arange(size,device=edges.device)
        allowed = source[:,None,:].eq(nodes[None,:,None]) & kind[:,None,:].ne(0) & source[:,None,:].ne(0)
        destinations = F.one_hot(target,size).float()
        trace = []
        for command in program.unbind(1):
            logits = (keys*self.query(command)[:,None]).sum(-1)/keys.size(-1)**.5
            scores = logits[:,None,:].expand_as(allowed).masked_fill(~allowed,-torch.inf)
            weights = torch.cat((self.unknown.expand(*scores.shape[:2],1),scores),-1).softmax(-1)
            mixed = (frontier[:,None]@weights).squeeze(1)
            following = (mixed[:,None,1:]@destinations).squeeze(1)
            following = following+F.pad(mixed[:,:1],(0,size-1))
            frontier = torch.where(command[:,None].eq(0),frontier,following)
            trace.append(frontier)
        return torch.stack(trace,1)
