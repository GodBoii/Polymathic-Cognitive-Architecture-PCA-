"""Causal evidence summaries for a staged reader. No reference values enter these features."""
from dataclasses import dataclass

import torch

from data_pipeline.evidence import normalize
from model_core.abstention import candidates,decide
from model_core.arbitration import arbitrate,article_id
from model_core.library import terms
from model_core.reasoning import Verdict
from model_core.revision import reconsider


STAGES = ("retrieve","hypothesize","verify","revise")


@dataclass
class Step:
    verdict: Verdict
    features: torch.Tensor


def summarize(question,items,result):
    docs = {r["doc"]["source"]:r["doc"] for r in items}
    names = {}
    for row in items:
        if row["allowed"]:
            name = normalize(row["answer"])
            if name and name not in normalize(question):
                names.setdefault(name,set()).add(article_id(row["doc"]["source"]))
    value = result.render()["answer"]
    query = normalize(question).split()
    scores = sorted((len(v) for v in names.values()),reverse=True)+[0,0]
    features = [
        min(len(terms(question)),12)/12,min(len(docs),24)/24,min(len(names),60)/60,
        max((d["coverage"] for d in docs.values()),default=0.),
        max((r["confidence"] for r in items),default=0.),
        max((r["peak"] for r in items),default=0.),
        min(scores[0],5)/5,min(scores[1],5)/5,int(scores[0]==scores[1]),
        int(value is not None),result.score or 0.,
        min(len(names.get(normalize(value or ""),())),5)/5,
        int(bool(value and value.isnumeric())),int(bool(value and value.istitle())),
        int(any(d.get("linked") for d in docs.values())),
        *[int(query[0]==kind) for kind in ("who","what","when","where","how","which")]]
    return Step(result,torch.tensor(features,dtype=torch.float32))


def initial(question,items,competition,abstain):
    options,x = candidates(question,items,competition)
    return summarize(question,items,decide(options,x,abstain))


def expanded(question,base,extra,state):
    first,options,x = reconsider(question,base,extra,state["competition"],state["abstain"])
    return summarize(question,base+extra,arbitrate(question,first,options,x,base+extra,
                      state["revision"],state["arbitration"]))


@dataclass(frozen=True)
class StagedResult(Verdict):
    operations: tuple = ()
    passages: int = 0
    stopped: str = ""
    diagnosis: str | None = None
    action: str | None = None
    initial_answer: str | None = None

    def render(self):
        result = dict(super().render(),operations=list(self.operations),
                      passages_read=self.passages,stop_reason=self.stopped)
        if self.diagnosis:
            result.update(diagnosis=self.diagnosis,action=self.action,initial_answer=self.initial_answer,
                          changed=self.initial_answer!=result["answer"])
        return result


@torch.inference_mode()
def control(policy,blocks,settings,observe,force=False):
    """Only call the next evidence supplier after choosing to continue."""
    device = next(policy.parameters()).device
    memory = None
    passages = 0
    def finish(verdict,n,reason):
        review = verdict.render()
        return StagedResult(verdict.method,verdict.source,verdict.evidence,verdict.bounds,
                            verdict.steps,verdict.reason,verdict.score,STAGES[:n],passages,reason,
                            review.get("diagnosis"),review.get("action"),review.get("initial_answer"))
    for i in range(3):
        step,count = observe(i)
        passages += count
        x = step.features[None].to(device)
        output,memory = policy.step(blocks,i,x,memory)
        if i<2 and not force and float(output[0,1]-.25*output[0,2])<settings[i]:
            return finish(step.verdict,i+1,"low expected benefit of another search")
        if i==1:
            draft = step.verdict
    decision,_ = policy.step(blocks,3,x,memory)
    if not force and float(decision[0,2]-decision[0,1])>settings[2]:
        return finish(draft,4,"revision risk exceeded expected benefit")
    return finish(step.verdict,4,"completed evidence review")


def search(session,question,docs):
    from model_core.recheck import acquire
    from model_core.researcher import read
    base = []
    heads = {k:getattr(session,k) for k in ("competition","abstain","revision","arbitration")}
    def observe(i):
        if i==0:
            batch = docs
        elif i==1:
            batch = session.archive.expand(question,docs)
            docs.extend(batch)
        else:
            batch = acquire(session.search,session.archive.articles,question,docs)
        groups = read(session,[(question,d) for d in batch],depth=5) if batch else []
        items = [r for group in groups for r in group]
        if i==2:
            return expanded(question,base,items,heads),len(batch)
        base.extend(items)
        return initial(question,base,session.competition,session.abstain),len(batch)
    return control(session.operations,session.model.core.encoder,session.stop_settings,
                   observe,session.force_review)
