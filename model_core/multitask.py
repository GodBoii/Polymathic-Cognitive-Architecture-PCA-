"""Joint PCA with the same recurrent cell for evidence, actions, dates and media."""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.contrast import Contrast
from model_core.grounded_media import MediaMatch,observe,queries
from model_core.joint import JointPCA
from train.date_memory import DateMemory


ACTIONS = ("inspect","version","validate","edit","connector","visual","other","stop")
FAILED = 7
BEGIN = 8


def order_logits(left,right):
    """Log odds of earlier vs later, excluding ties in the two year distributions."""
    def earlier(a,b):
        below = F.pad(a.cumsum(-1)[...,:-1],(1,0))
        return (below*b).sum(-1).clamp_min(1e-12).log()
    a,b = left.float().softmax(-1),right.float().softmax(-1)
    return earlier(a,b)-earlier(b,a)


class ActionContext(nn.Module):
    """Combine task evidence with observed tool frequencies and recent transitions."""
    def __init__(self,width):
        super().__init__()
        self.prompt = nn.Linear(width,8,bias=False)
        self.events = nn.Linear(9*3+1,8)
        for p in self.parameters():
            nn.init.zeros_(p)

    def forward(self,x,history):
        current = F.one_hot(history,9).to(x.dtype)
        previous = F.pad(current[:,:-1],(0,0,1,0))
        steps = current.new_ones(current.shape[:2]+(1,)).cumsum(1)
        frequencies = current.cumsum(1)/steps
        observed = torch.cat((current,previous,frequencies,steps.log()/4),-1)
        return self.prompt(x)[:,None]+self.events(observed)


class TransitionCorrection(nn.Module):
    """Predict a residual for each observed transition, including start and failure."""
    def __init__(self,width):
        super().__init__()
        self.pairs = nn.Embedding(81,len(ACTIONS))
        self.prompt = nn.Linear(width,3*len(ACTIONS),bias=False)
        nn.init.zeros_(self.pairs.weight)
        nn.init.zeros_(self.prompt.weight)

    def forward(self,x,h):
        previous = F.pad(h[:,:-1],(1,0),value=BEGIN)
        category = h.eq(BEGIN).long()+2*h.eq(FAILED).long()
        task = self.prompt(x).view(len(x),3,-1)
        return self.pairs(9*previous+h)+task.gather(1,category[...,None].expand(-1,-1,len(ACTIONS)))


class ActionDuration(nn.Module):
    """Learn when to switch tasks given the current streak and original task."""
    def __init__(self,width):
        super().__init__()
        self.duration = nn.Embedding(9*6,len(ACTIONS))
        self.intent = nn.Linear(width,9*len(ACTIONS),bias=False)
        nn.init.zeros_(self.duration.weight)
        nn.init.zeros_(self.intent.weight)

    def forward(self,x,h):
        steps = torch.arange(h.size(1),device=h.device)[None]
        changed = h.ne(F.pad(h[:,:-1],(1,0),value=-1))
        start = (steps*changed).cummax(1).values
        bucket = (steps-start).clamp_max(5)
        conditioned = self.intent(x).view(len(x),9,-1)
        return self.duration(6*h+bucket)+conditioned.gather(1,h[...,None].expand(-1,-1,len(ACTIONS)))


class MultitaskPCA(JointPCA):
    def __init__(self,width,layers,entities,vocabulary,task_skip=False,action_context=False,ordinal=False,
                 transitions=False,duration=False,expanded=False,language=False,factual=False,transfer=False):
        super().__init__(width,layers)
        self.contrast = Contrast()
        self.matcher = MediaMatch(width)
        self.ordinal = ordinal
        self.calendar = DateMemory(entities)
        self.task = nn.Linear(vocabulary+1,128)
        self.task_skip = nn.Linear(vocabulary+1,len(ACTIONS),bias=False) if task_skip else None
        if task_skip:
            nn.init.zeros_(self.task_skip.weight)
        self.action_context = ActionContext(vocabulary+1) if action_context else None
        self.transitions = TransitionCorrection(vocabulary+1) if transitions else None
        self.duration = ActionDuration(vocabulary+1) if duration else None
        self.event = nn.Embedding(9,128)
        self.next_action = nn.Linear(128,len(ACTIONS))
        self.topics = nn.Linear(128,vocabulary)
        self.sense = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.visual_feedback = nn.Linear(128,width)
        self.year_feedback = nn.Linear(128,128)
        self.earlier = nn.Linear(128,1)
        self.document = nn.Sequential(nn.Linear(24,128),nn.Tanh())
        self.support = nn.Linear(128,1)
        for head in (self.visual_feedback,self.year_feedback):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if expanded:
            from model_core.expansion import UNIFIED, expand
            expand(self, UNIFIED)
        if language:
            from model_core.grammar_bridge import LanguageWorkspace
            self.workspace.language = LanguageWorkspace()
        if factual:
            from model_core.factual_memory import FactualMemory
            self.workspace.factual = FactualMemory()
        if transfer:
            if not factual:
                raise ValueError("Composition requires factual memory")
            from model_core.transfer import Transfer
            self.workspace.transfer = Transfer()

    def actions(self,x,history):
        if history.ndim!=2 or not 1<=history.size(1)<=65:
            raise ValueError("Supply a start marker and up to 64 observed events")
        state = self.task(x).tanh()
        predictions = []
        for event in self.event(history).unbind(1):
            state = self.workspace.refine(event,state)
            predictions.append(self.next_action(state))
        logits = torch.stack(predictions,1)
        if self.task_skip is not None:
            logits = logits + self.task_skip(x)[:,None]
        if self.action_context is not None:
            logits = logits + self.action_context(x,history)
        if self.transitions is not None:
            logits = logits + self.transitions(x,history)
        if self.duration is not None:
            logits = logits + self.duration(x,history)
        return logits,self.topics(state)

    def years(self,ids):
        x = self.calendar.entity(ids)
        z = self.workspace.refine(x,x)
        return self.calendar.years(x+.05*self.year_feedback(z)).view(-1,2,524)

    def compare_years(self,left,right):
        if self.ordinal:
            return order_logits(self.years(left)[:,0],self.years(right)[:,0])
        x,y = self.calendar.entity(left),self.calendar.entity(right)
        # Subtract the two scalar scores so the learned intercept cancels.
        return (self.earlier(self.workspace.refine(x,y))-self.earlier(self.workspace.refine(y,x))).flatten()

    def support_scores(self,prompt,features):
        state = self.recall.think(prompt)[0]
        return self.support(self.workspace.refine(self.document(features),state)).flatten()

    def match_media(self,kind,states,bank):
        h = self.sense(states)
        feedback = self.workspace.refine(h,h)
        return self.matcher(kind,states+.05*self.visual_feedback(feedback),bank)

    def media_loss(self,sp,kind,x,target,caption):
        states,base = observe(self.core,kind,x)
        logits = self.match_media(kind,states,queries(self,sp,kind))
        z = self.core.encode(text=caption,mask=caption.ne(3))
        if kind=="image":
            labels = F.one_hot(target[:,:,0].long(),81).amax(1)[:,1:].float()
            labels = labels/labels.sum(1,keepdim=True).clamp_min(1)
            output = self.image(self.core.high_resolution(z),z)
            generation = F.l1_loss(output,x)
        elif kind=="video":
            labels = target
            output = self.core.media(z,"video")
            generation = F.l1_loss(output,x)+.25*(output-x).diff(dim=1).abs().mean()
        else:
            labels = target
            output = F.softplus(self.core.sound(z.mean(1)).reshape(-1,129,49))
            generation = F.mse_loss(output,self.core.spectrum(x))
        return F.cross_entropy(logits,labels)+.2*F.cross_entropy(base,labels)+generation
