"""Read independently retrieved passages and combine supporting sources."""
from collections import defaultdict
import re

import torch

from data_pipeline.evidence import normalize
from model_core.contrast import adjust_batch
from model_core.library import terms
from model_core.reader import batch, features, words
from model_core.reasoning import Verdict, conflict


def compatible(question,answer):
    q = normalize(question)
    a = normalize(answer)
    if not a or len(words(a))>18 or re.search(r"https?://|\n",answer):
        return False
    if q.startswith(("when ","what year ","in which year ","how many ","how much ")):
        return bool(re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|million)\b",a))
    if q.startswith(("who ","where ")):
        return any(w[0].isupper() for w in answer.split() if w)
    return True


@torch.inference_mode()
def read(session,examples,*,depth=1):
    """Examples contain only (question, source row) pairs."""
    items = [features(doc["context"],q) for q,doc in examples]
    x,qids = batch(items,session.device)
    prompts = [torch.tensor(session.sp.encode("Question: "+q+"\nAnswer:",add_bos=True))
               for q,_ in examples]
    p = torch.nn.utils.rnn.pad_sequence(prompts,batch_first=True,padding_value=3).to(session.device)
    history,pairs = session.model(x,qids,p,texts=[(doc["context"],q) for q,doc in examples])
    if hasattr(session.model,"contrast"):
        history = adjust_batch(history,session.model.contrast,session.contrast_scale,
                               [(doc["context"],q) for q,doc in examples],pairs)
    logits,check,related = history[-1]
    if not 1<=depth<=8:
        raise ValueError("Expected one to eight hypotheses per passage")
    indices = logits.argsort(descending=True,stable=True)[:,:depth]
    selected = pairs.gather(1,indices.unsqueeze(-1).expand(-1,-1,2)).tolist()
    scores = logits.softmax(1).gather(1,indices).tolist()
    confidence = (check.gather(1,indices).sigmoid()*related.sigmoid()[:,None]).tolist()
    valid = logits.gather(1,indices).gt(-1000).tolist()
    proposals = []
    for i,((question,doc),item) in enumerate(zip(examples,items)):
        text = doc["context"]
        consistent = not conflict(question,text)
        group = []
        for j,(a,b) in enumerate(selected[i]):
            if j and not valid[i][j]:
                continue
            bounds = (item[2][a].start(),item[2][b].end())
            value = text[slice(*bounds)]
            score = confidence[i][j]
            allowed = valid[i][j] and score>0 and compatible(question,value) and consistent
            group.append(dict(doc=doc,bounds=bounds,answer=value,confidence=score,
                              peak=scores[i][j],allowed=allowed))
        proposals.append(group[0] if depth==1 else group)
    return proposals


def select(question,proposals,threshold):
    groups = defaultdict(dict)
    for row in proposals:
        doc = row["doc"]
        if not row["allowed"] or doc["coverage"]<.55:
            continue
        name = normalize(row["answer"])
        if name in normalize(question) and len(name)>2:
            continue
        # An article can contribute only one vote per answer.
        evidence = row["confidence"]*(.75+.25*row["peak"])*doc["coverage"]
        previous = groups[name].get(doc["source"])
        if not previous or previous[0]<evidence:
            groups[name][doc["source"]] = (evidence,row)
    ranked = []
    for sources in groups.values():
        votes = sorted(sources.values(),key=lambda v:v[0],reverse=True)
        best,item = votes[0]
        ranked.append((best+.18*sum(s for s,_ in votes[1:3]),item))
    ranked.sort(key=lambda v:v[0],reverse=True)
    if not ranked or ranked[0][0]<threshold or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.08):
        return Verdict("library","local index","",None,len(proposals),"insufficient or conflicting support")
    score,item = ranked[0]
    source = item["doc"]
    return Verdict("library",source["source"],source["context"],item["bounds"],len(proposals),
                   "retrieved passage",score)


def usable(question,docs):
    if len(words(question))>32 or not terms(question):
        return []
    return [d for d in docs if d["coverage"]>=.55 and 0<len(words(d["context"]))<=512]
