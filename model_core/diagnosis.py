"""Diagnose an initial answer against scoped claims, then verify any replacement."""
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

import torch

from data_pipeline.evidence import normalize
from model_core.reasoning import Verdict


class Cause(str,Enum):
    SUPPORTED = "supported"
    MISSING = "missing knowledge"
    AMBIGUOUS = "ambiguity"
    CONFLICT = "contradictory evidence"
    REASONING = "incorrect reasoning"


@dataclass(frozen=True)
class Claim:
    subject: str
    relation: str
    value: str
    source: str


@dataclass(frozen=True)
class Review(Verdict):
    diagnosis: str = ""
    action: str = ""
    initial: str | None = None

    def render(self):
        output = super().render()
        return dict(output,diagnosis=self.diagnosis,action=self.action,
                    initial_answer=self.initial,changed=self.initial!=output["answer"])


def reviewed(first,final,cause,action):
    return Review(final.method,final.source,final.evidence,final.bounds,final.steps,
                  final.reason,final.score,cause.value,action,first.render()["answer"])


def observations(claims,relation,proposal):
    """All claims belong to the question's candidate entities. Count each source once."""
    matches = defaultdict(set)
    sources = defaultdict(set)
    others = set()
    for c in claims:
        value = normalize(c.value)
        if c.relation==relation:
            matches[c.subject].add(value)
            sources[value].add(c.source)
        else:
            others.add(value)
    draft = normalize(proposal or "")
    return [min(len(matches),3),min(len(sources),3),
            min(max(map(len,matches.values()),default=0),3),
            min(max(map(len,sources.values()),default=0),3),
            min(len(set.union(set(),*sources.values())),3),
            int(bool(draft)),int(draft in sources),int(draft in others),
            int(relation in ("birthDate","deathDate")),min(len(others),3)]


def predict(claims,relation,proposal,model):
    x = torch.tensor(observations(claims,relation,proposal),dtype=torch.float32)
    logits = (model["hidden"]@x+model["offset"]).relu()
    return Cause(model["labels"][int((model["out"]@logits+model["bias"]).argmax())])


def diagnose(claims,relation,proposal,model):
    prediction = predict(claims,relation,proposal,model)
    relevant = [c for c in claims if c.relation==relation]
    # A classifier cannot authorize merging namesakes or voting away a conflict.
    if not relevant:
        return Cause.MISSING
    if len({c.subject for c in relevant})>1:
        return Cause.AMBIGUOUS
    if len({normalize(c.value) for c in relevant})>1:
        if relation in ("birthDate","deathDate") and len({c.source for c in relevant})>1:
            return Cause.CONFLICT
        return Cause.AMBIGUOUS
    return prediction
