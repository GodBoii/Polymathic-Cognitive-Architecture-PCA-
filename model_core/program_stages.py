"""Identify the goal, bind intermediate roles, then check a proposed relation sequence."""
import torch
from torch import nn
from torch.nn import functional as F


class ProgramStages(nn.Module):
    def __init__(self,width,classes):
        super().__init__()
        self.tags = nn.Parameter(torch.randn(3,width)*.01)
        self.count = nn.Linear(width,3)
        self.field = nn.Linear(width,classes)
        self.inject = nn.Linear(classes+3,width)
        self.binding = nn.Linear(width,classes)
        self.check = nn.Sequential(nn.Linear(width+classes,64),nn.GELU(),nn.Linear(64,1))
        self.correction = nn.Linear(width,classes)
        self.proposal = nn.Embedding(classes,width)
        nn.init.normal_(self.proposal.weight,std=.03)

    def forward(self,blocks,reader,ids,proposal=None,adaptive=False):
        if adaptive and (len(ids)!=1 or self.training or proposal is not None):
            raise ValueError("Adaptive decoding requires one evaluation query")
        tokens = torch.cat((reader.queries.expand(len(ids),-1,-1),reader.words(ids)),1)
        mask = F.pad(ids.eq(0),(reader.slots,0),value=False)
        state = blocks[0](tokens+reader.positions[:tokens.size(1)],key_padding_mask=mask)

        def step(index,state):
            update = state+self.tags[index]
            for i in range(1,len(blocks)-1):
                update = blocks[i](update,key_padding_mask=mask)
            update = reader.norm(update)
            state = .5*(state+update+reader.adapter(update))
            out = blocks[-1](state,key_padding_mask=mask)[:,:reader.slots]
            return state,reader.readout[0](out)

        state,h = step(0,state)
        goal = self.field(h.mean(1))
        count = self.count(h.mean(1))
        result = dict(goal=goal,count=count)
        if adaptive and count.softmax(-1)[0,0]>.97 and goal.softmax(-1).amax()>.97:
            return result
        summary = self.inject(torch.cat((goal.softmax(-1),count.softmax(-1)),1))
        state,h = step(1,state+summary[:,None]*.1)
        binding = self.binding(h)
        result["binding"] = binding
        if adaptive:
            p,labels = binding.softmax(-1).max(-1)
            n = int(count.argmax(1))+1
            if (p.min()>.97 and count.softmax(-1).amax()>.97 and labels[0,n-1]==goal.argmax()
                    and labels[0,:n].ne(0).all() and labels[0,n:].eq(0).all()):
                return result
        if proposal is None:
            proposal = binding.argmax(-1)
        feedback = self.proposal(proposal)
        state,h = step(2,state+F.pad(feedback,(0,0,0,state.size(1)-feedback.size(1))))
        candidates = F.one_hot(proposal,binding.size(-1)).float()
        result["valid"] = self.check(torch.cat((h,candidates),-1)).squeeze(-1)
        result["corrected"] = self.correction(h)
        return result


def program_ids(result):
    if "binding" not in result:
        return F.pad(result["goal"].argmax(-1)[:,None],(0,3))
    draft = result["binding"].argmax(-1)
    if "valid" not in result:
        return draft
    change = (result["valid"]<0) & (result["corrected"].softmax(-1).amax(-1)>
                                   result["binding"].softmax(-1).amax(-1))
    return torch.where(change,result["corrected"].argmax(-1),draft)
