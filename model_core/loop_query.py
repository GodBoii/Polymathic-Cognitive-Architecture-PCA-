"""Decode a bounded relation program and check each neural transition against local records."""
from dataclasses import dataclass
from urllib.parse import quote

import torch

from data_pipeline.loop_questions import LABELS,VOCAB,NAMES,mask_subject
from data_pipeline.typed_facts import key
from model_core.edge_loop import EdgeLoop
from model_core.library import open_index
from model_core.middle_loop import MiddleLoop
from model_core.predicate import role
from model_core.reasoning import Verdict
from train.date_memory import DateMemory


@dataclass(frozen=True)
class LoopResult(Verdict):
    passes: int = 0
    program: tuple = ()
    operations: tuple = ()
    facts: tuple = ()

    def render(self):
        output = dict(super().render(),encoder_passes=self.passes,program=list(self.program))
        if self.operations:
            output["program_operations"] = list(self.operations)
        return output


def decode(logits,minimum=.75):
    probabilities,labels = logits.softmax(-1).max(-1)
    ids = labels.tolist()
    if 0 not in ids or ids[0]==0 or min(probabilities.tolist())<minimum:
        return ()
    length = ids.index(0)
    path = tuple(LABELS[i] for i in ids[:length])
    if any(ids[length:]) or "unknown" in path:
        return ()
    return path


def records(typed,dates,title):
    for db in (typed,dates):
        for subject,kind,value in db.execute("SELECT subject,kind,object FROM facts WHERE key=?",(key(title),)):
            if role(kind) in NAMES:
                yield subject,role(kind),value


def follow(typed,dates,walker,title,path,passes,recall=None):
    proof,sources,facts = [],[],[]
    def answer(value,reason):
        text = "\n".join(proof)
        bounds = (len(text)-len(value),len(text)) if value else None
        return LoopResult("loop"," | ".join(sources) or "offline indexes",text,bounds,
                          len(proof),reason,None,passes,path,facts=tuple(facts))
    visited = set()
    for step,kind in enumerate(path):
        rows = set(records(typed,dates,title))
        if step or "(" in title:
            rows = {r for r in rows if r[0].casefold()==title.casefold()}
        matches = {(a,b) for a,k,b in rows if k==kind}
        if not matches:
            return answer(None,"missing "+kind)
        if len(matches)!=1:
            return answer(None,"multiple subjects or values for "+kind)
        subject,expected = next(iter(matches))
        if recall and kind in ("birthDate","deathDate"):
            years = recall(subject)
            if years is not None and years[int(kind=="deathDate")]!=int(expected[:4]):
                return answer(None,"calendar and indexed year disagree")
        if not step and subject.casefold()!=title.casefold() and kind!="director":
            return answer(None,"title needs a qualifier")
        if subject in visited or expected in visited or expected==subject:
            return answer(None,"cyclic evidence")
        visited.add(subject)
        # Bind local node IDs only. The learned transition competes with all
        # other relationships for this subject, including the unknown node.
        neighbors = sorted((k,b) for a,k,b in rows if a==subject)
        if len(neighbors)>128:
            return answer(None,"too many alternatives")
        values = sorted({b for _,b in neighbors})
        edges = torch.tensor([[[1,LABELS.index(k),2+values.index(b)] for k,b in neighbors]])
        probs = walker(torch.tensor([1]),torch.tensor([[LABELS.index(kind)]]),edges,len(values)+2)[0,0]
        score,index = probs.max(0)
        if index<2 or score<.8 or values[int(index)-2]!=expected:
            return answer(None,"transition did not verify")
        title = values[int(index)-2]
        proof.append(f"{subject} [{kind}] {title}")
        facts.append((subject,kind,title))
        sources.append("https://dbpedia.org/resource/"+quote(subject.replace(" ","_"),safe="()"))
    return answer(title,"verified historical statements")


class LoopQuery:
    def __init__(self,state,folder,core,timeline):
        if state["vocab"]!=VOCAB or tuple(state["labels"])!=LABELS:
            raise ValueError("Incompatible loop vocabulary")
        self.blocks = core.encoder
        self.device = next(core.parameters()).device
        self.reader = MiddleLoop(core.cfg.d_model,len(VOCAB)+1,len(LABELS))
        self.variants = state["variants"]
        self.reader.load_state_dict(state["weights"])
        self.reader.to(self.device).eval()
        self.walker = EdgeLoop(len(LABELS))
        self.walker.load_state_dict(state["edges"])
        self.walker.eval()
        self.mode,self.depth = state["mode"],state["depth"]
        self.stages = None
        if "stages" in state:
            from model_core.program_stages import ProgramStages
            self.stages = ProgramStages(core.cfg.d_model,len(LABELS))
            self.stages.load_state_dict(state["stages"])
            self.stages.to(self.device).eval()
        self.timeline = timeline
        memory = state["years"]
        self.ids = {name:i for i,name in enumerate(memory["names"])}
        self.calendar = DateMemory(len(self.ids))
        self.calendar.load_state_dict(memory["weights"])
        self.calendar.eval()
        self.dates = open_index(folder/"dates_index.sqlite")

    def configure(self,variant,depth=None):
        """Switch trained adapters explicitly for inference-time loop comparisons."""
        choices = {"single":("direct",1),"direct":("direct",3),
                   "residual":("residual",3),"gated":("gated",3)}
        if variant not in choices or (depth is not None and not 1<=depth<=6):
            raise ValueError("Invalid loop variant or pass count")
        mode,trained = choices[variant]
        self.reader.load_state_dict(self.variants[f"{mode}{trained}"])
        self.stages = None
        self.mode,self.depth = mode,trained if depth is None else depth

    @torch.inference_mode()
    def recall(self,name):
        if name in self.ids:
            logits = self.calendar(torch.tensor([self.ids[name]]))
        elif name.casefold() in self.timeline.ids:
            idx = self.timeline.ids[name.casefold()]
            logits = self.timeline.network.years(torch.tensor([idx],device=self.device))
        else:
            return None
        return (logits[0].argmax(-1)+1500).tolist()

    def close(self):
        self.dates.close()

    @torch.inference_mode()
    def plan(self,typed,question,adaptive=False):
        parsed = mask_subject(question)
        if not parsed:
            return None
        title,ids = parsed
        if self.stages is not None:
            from dataclasses import replace
            from model_core.program_stages import program_ids
            out = self.stages(self.blocks,self.reader,ids[None].to(self.device),adaptive=adaptive)
            passes = 1+int("binding" in out)+int("valid" in out)
            actions = ("identify goal","bind relations","verify steps")[:passes]
            values = program_ids(out)[0].tolist()
            count = int(out["count"].argmax())+1
            goal = int(out["goal"].argmax())
            path = tuple(LABELS[i] for i in values[:count])
            if (any(values[count:]) or values[count-1]!=goal or not all(k in NAMES for k in path)
                    or out["count"].softmax(-1).max()<.75 or out["goal"].softmax(-1).max()<.75):
                return LoopResult("loop","offline indexes","",None,0,"inconsistent relation program",
                                  None,passes,(),actions)
            result = follow(typed,self.dates,self.walker,title,path,passes,self.recall)
            return replace(result,operations=actions)
        trace = self.reader(self.blocks,ids[None].to(self.device),self.mode,self.depth,adaptive)
        path = decode(trace[-1][0])
        passes = len(trace) if adaptive else self.depth
        if not path:
            return LoopResult("loop","offline indexes","",None,0,"uncertain relation program",None,passes,())
        return follow(typed,self.dates,self.walker,title,path,passes,self.recall)
