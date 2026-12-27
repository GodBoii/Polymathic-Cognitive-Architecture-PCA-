"""Compare alternative source spans and reject weak or conflicting winners."""
import re

import torch

from data_pipeline.evidence import normalize
from model_core.contrast import stem
from model_core.evidence_rank import choose_scored,evidence_features
from model_core.library import terms
from model_core.reasoning import supports_relation


def features(question,items):
    query = set(map(stem,terms(question)))
    rows = []
    for item in items:
        text = item["doc"]["context"]
        a,b = item["bounds"]
        left = re.split(r"[.!?;\n]",text[:a])[-1]
        right = re.split(r"[.!?;\n]",text[b:],maxsplit=1)[0]
        local = set(map(stem,terms(left+" "+right)))
        close = set(map(stem,terms(left[-60:]+" "+right[:60])))
        title = set(map(stem,terms(item["doc"]["title"])))
        answer = item["answer"]
        rows.append([len(query&region)/max(1,len(query)) for region in
                     (local,close,title|local,title|close)] + [
            int(bool(query) and query<=title|local),int(bool(query) and query<=local),
            int(bool(re.search(r"\b(?:not|never|no)\b",left,re.I))),
            int(bool(re.fullmatch(r"\d{4}",answer))),int(answer.isalpha()),
            int(answer[0].isupper()),int(answer[-1].isalnum()),int(len(answer)<=2),
            min(len(query),10)/10, min(len(answer.split()),6)/6,
            item["peak"]*item["confidence"],item["doc"]["coverage"]*item["peak"]])
    return torch.cat((evidence_features(question,items),torch.tensor(rows)),1)


def verify(question,items,weights):
    if not items:
        return choose_scored(question,[],[],weights["threshold"])
    scores = (features(question,items) @ weights["coef"] + weights["bias"]).sigmoid().tolist()
    checked = [dict(row,allowed=row["allowed"] and bool(normalize(row["answer"])) and
                    supports_relation(question,row["doc"]["context"],row["bounds"])) for row in items]
    return choose_scored(question,checked,scores,weights["threshold"])
