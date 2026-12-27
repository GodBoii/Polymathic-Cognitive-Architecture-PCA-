"""Compose learned year facts, requiring agreement with the pinned article before use."""
import re

import torch

from model_core.biography import biography
from model_core.reasoning import Verdict
from train.date_memory import DateMemory


class Timeline:
    @classmethod
    def shared(cls,rows,network):
        timeline = cls.__new__(cls)
        timeline.rows = rows
        timeline.ids = {r[0].casefold():i for i,r in enumerate(rows)}
        timeline.network = network
        return timeline

    def __init__(self,path):
        artifact = torch.load(path,map_location="cpu",weights_only=True)
        self.rows = artifact["rows"]
        self.ids = {r[0].casefold():i for i,r in enumerate(self.rows)}
        self.model = DateMemory(len(self.rows))
        self.model.load_state_dict(artifact["weights"])
        self.model.eval()

    @torch.inference_mode()
    def verified(self,db,name):
        index = self.ids.get(name.strip().casefold())
        if index is None:
            return None
        if hasattr(self,"network"):
            device = self.network.calendar.entity.weight.device
            scores = self.network.years(torch.tensor([index],device=device))
        else:
            scores = self.model(torch.tensor([index]))
        years = (scores.argmax(-1)[0]+1500).tolist()
        row = biography(db,self.rows[index][0])
        if row is None or row[-1] is None or years!=[row[-2].year,row[-1].year]:
            return None
        return row

    def plan(self,db,question):
        q = question.strip().rstrip("?")
        m = re.fullmatch(r"did (.+?) and (.+?) live at the same time",q,re.I)
        gap = re.fullmatch(r"how many calendar years (?:are |were )?between the births of (.+?) and (.+)",q,re.I)
        lived = re.fullmatch(r"who lived longer[,:]? (.+?) or (.+)",q,re.I)
        request = m or gap or lived
        if not request:
            return None
        a,b = [self.verified(db,name) for name in request.groups()]
        if not a or not b or a[0]==b[0]:
            return Verdict("timeline","local index","",None,1,"missing or unverified dates")
        if m:
            answer = "yes" if max(a[4],b[4])<=min(a[5],b[5]) else "no"
        elif gap:
            answer = str(abs(a[4].year-b[4].year))
        else:
            diff = (a[5]-a[4])-(b[5]-b[4])
            answer = "equal" if not diff.days else a[0] if diff.days>0 else b[0]
        evidence = "\n".join(f"{r[0]} {r[4]} to {r[5]}" for r in (a,b))+"\nComputed result "
        return Verdict("timeline",a[2]+" | "+b[2],evidence+answer,
                       (len(evidence),len(evidence)+len(answer)),3,"checked both year pairs against source dates")
