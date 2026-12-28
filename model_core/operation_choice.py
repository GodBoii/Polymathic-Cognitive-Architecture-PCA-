"""Select the next source from observed evidence, then reconsider whether to continue."""
import torch
from torch import nn

from model_core.staged import initial,expanded,StagedResult


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(45,48),nn.Tanh(),nn.Dropout(.15),nn.Linear(48,3))

    def forward(self,start,current,visited):
        inputs = torch.cat((start,current,nn.functional.one_hot(visited,3).float()),1)
        logits = self.encoder(inputs)
        actions = torch.arange(3,device=start.device)
        invalid = (visited[:,None]!=0)&(visited[:,None]==actions)
        return logits.masked_fill(invalid,-torch.inf)


def choose(policy,start,current,visited,penalty):
    scores = policy(start,current,visited)
    return (scores-scores.new_tensor([0.,penalty,penalty])).argmax(1)


@torch.inference_mode()
def search(session,question,docs):
    from model_core.recheck import acquire
    from model_core.researcher import read
    heads = {k:getattr(session,k) for k in ("competition","abstain","revision","arbitration")}
    cache = {}
    operations = ["retrieve"]
    def extract(batch):
        fresh = [d for d in batch if (d["source"],d["context"]) not in cache]
        if fresh:
            groups = read(session,[(question,d) for d in fresh],depth=5)
            for d,items in zip(fresh,groups,strict=True):
                cache[d["source"],d["context"]] = items
        return [dict(r,doc=d) for d in batch for r in cache[d["source"],d["context"]]]
    base = extract(docs)
    step = initial(question,base,session.competition,session.abstain)
    start = step.features[None]
    visited = 0
    for _ in range(2):
        action = int(choose(session.choice,start,step.features[None],torch.tensor([visited]),
                            session.search_penalty))
        if action==0:
            break
        if action==1:
            operations.append("expand titles")
            batch = session.archive.expand(question,docs)
            base.extend(extract(batch))
            docs.extend(batch)
            if not visited:
                step = initial(question,base,session.competition,session.abstain)
        if action==2 or visited==2:
            operations.append("search bodies" if action==2 else "reconcile sources")
            extra = acquire(session.search,session.archive.articles,question,docs)
            step = expanded(question,base,extract(extra),heads)
        visited = action
    result = step.verdict
    info = result.render()
    return StagedResult(result.method,result.source,result.evidence,result.bounds,result.steps,
                        result.reason,result.score,tuple(operations),len(cache),
                        "policy stopped" if len(operations)<3 else "sources exhausted",
                        info.get("diagnosis"),info.get("action"),info.get("initial_answer"))
