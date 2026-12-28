"""Generate and rank directional programs over the available graph, using question text only."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re
from urllib.parse import quote

import torch
from torch import nn

from data_pipeline.natural_programs import tokens
from model_core.contrast import stem
from model_core.library import STOP
from model_core.reasoning import Verdict


@lru_cache(maxsize=4096)
def pieces(relation):
    return tuple(stem(w) for w in tokens(re.sub(r"([a-z])([A-Z])",r"\1 \2",relation)))


def mentions(db,question):
    spans = list(re.finditer(r"\w+",question))
    if not 2<=len(spans)<=40:
        return []
    words = tokens(question)
    candidates = {}
    for i in range(len(words)):
        for j in range(i+1,min(i+14,len(words))+1):
            name = question[spans[i].start():spans[j-1].end()]
            if len(name)<3 or all(w in STOP or w.isnumeric() for w in words[i:j]):
                continue
            candidates[name] = i,j
    if not candidates:
        return []
    sql = f"""WITH names(n) AS (VALUES {','.join('(?)' for _ in candidates)})
              SELECT n FROM names WHERE EXISTS
              (SELECT 1 FROM edges WHERE subject=n COLLATE NOCASE) OR EXISTS
              (SELECT 1 FROM edges WHERE object=n COLLATE NOCASE)"""
    hits = [r[0] for r in db.execute(sql,tuple(candidates))]
    selected = []
    for name in sorted(hits,key=lambda s:(-len(tokens(s)),-len(s),s)):
        i,j = candidates[name]
        if any(lo<=i and j<=hi for lo,hi in map(candidates.get,selected)):
            continue
        selected.append(name)
        if len(selected)==5:
            break
    return [(name,words[:candidates[name][0]]+["entity"]+words[candidates[name][1]:]) for name in selected]


def neighbors(db,name,reverse=False,limit=96):
    start,end = ("object","subject") if reverse else ("subject","object")
    query = f"SELECT {start},kind,{end} FROM edges WHERE {start}=? COLLATE NOCASE LIMIT ?"
    values = db.execute(query,(name,limit+1)).fetchall()
    if len(values)>limit:
        return []
    return sorted({(s,"^"+k if reverse else k,b) for s,k,b in values})


def programs(db,name,words,hints=(),explore=False):
    """Bound fan-out and preserve competing values instead of truncating a large relation."""
    first = neighbors(db,name)+neighbors(db,name,True)
    by_kind = defaultdict(set)
    for s,k,b in first:
        by_kind[k].add((s,b))
    query = set(map(stem,words))
    paths = {}
    budget = 20
    for k,links in by_kind.items():
        paths[(k,)] = [(a,b) for a,b in sorted(links)]
        if len(links)>4:
            continue
        if not (query.intersection(pieces(k)) or k in hints):
            if not explore or budget<len(links):
                continue
            budget -= len(links)
        for a,b in sorted(links):
            for title,r,obj in neighbors(db,b)+neighbors(db,b,True):
                if title!=b or obj==a or k.lstrip("^")==r.lstrip("^"):
                    continue
                paths.setdefault((k,r),[]).append((a,b,obj))
    return paths


def cues(words):
    return set(words)|{a+" "+b for a,b in zip(words,words[1:])}


def vector(words,path,lexicon):
    focus = [stem(w) for w in words if w not in STOP and w!="entity"]
    names = set().union(*(pieces(k) for k in path))
    overlap = names.intersection(focus)
    text = cues(words)
    row = [len(overlap)/max(1,len(names)),len(overlap)/max(1,len(set(focus))),
           int(bool(overlap)),len(path)-1, min(len(focus),8)/8,
           int("by" in words),int("whose" in words),int(words[-1]=="entity"),
           int(words[0]=="who"),int(words[0]=="where"),int(words[0]=="which")]
    for k in (path[0],path[1] if len(path)>1 else ""):
        parts = pieces(k)
        matches = [i for i,w in enumerate(words) if stem(w) in parts]
        learned = lexicon.get(k,{})
        weights = sorted([learned[w] for w in text if w in learned],reverse=True)
        row.extend([int(k.startswith("^")),len(set(parts)&set(focus))/max(1,len(parts)),
                    int(bool(matches)),max(matches,default=0)/len(words),
                    max(weights,default=0.),sum(weights[:3])/3])
    return row


class Ranker(nn.Module):
    def __init__(self,width=23):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def relation_hints(words,phrases):
    text = " "+" ".join(words)+" "
    return {kind for phrase,(kind,_,_) in phrases.items() if " "+phrase+" " in text}


def incomplete(question,name,path,phrases):
    from data_pipeline.natural_programs import mask
    words = mask(question,name)
    if not words:
        return True
    if words[0]=="when" or "year" in words or "first" in words or "last" in words:
        return True
    terminal = path[-1].lstrip("^")
    if set(words)&{"sings","sang","sung","recorded","performs"} and terminal not in {"artist","musicalArtist"}:
        return True
    if set(words)&{"wrote","written","authored"} and terminal not in {"writer","author","lyrics"}:
        return True
    # Reject an intermediate answer when the question requests another known field.
    required = relation_hints(words,phrases)
    field = {"born":"birthPlace","died":"deathPlace","award":"award",
             "nationality":"nationality","religion":"religion","occupation":"occupation",
             "spouse":"spouse","director":"director","producer":"producer","author":"author"}
    required.update(field[stem(w)] for w in words if stem(w) in field)
    return bool(required-{k.lstrip("^") for k in path})


def proposals(db,question,lexicon,phrases=None,explore=False):
    results = []
    for name,masked in mentions(db,question):
        hints = relation_hints(masked,phrases or {})
        for path,links in programs(db,name,masked,hints,explore).items():
            features = vector(masked,path,lexicon)
            if phrases is not None:
                present = {k.lstrip("^") for k in path}
                features.extend([int(bool(hints&present)),int(bool(hints-present))])
            results.append((name,path,links,features))
    return results


class FreeProgram:
    def __init__(self,folder,state):
        from model_core.library import open_index
        self.phrases = state.get("phrases")
        self.model = Ranker(25 if self.phrases is not None else 23)
        self.model.load_state_dict(state["weights"])
        self.model.eval()
        self.threshold = state["threshold"]
        self.lexicon = state["lexicon"]
        self.db = open_index(folder/"open_relations.sqlite")

    def close(self):
        self.db.close()

    @torch.inference_mode()
    def predict(self,question,explore=False):
        options = proposals(self.db,question,self.lexicon,self.phrases,explore)
        if not options:
            return None
        x = torch.tensor([r[3] for r in options],dtype=torch.float32)
        scores = torch.nn.functional.pad(self.model(x),(0,1)).softmax(0)[:-1]
        score,index = scores.max(0)
        name,path,links,_ = options[int(index)]
        return name,path,links,float(score)

    def plan(self,question,explore=False):
        words = tokens(question)
        if any(w in {"not","except","never","current","currently","latest","now","today","count","many"}
               for w in words):
            return None
        prediction = self.predict(question,explore)
        if not prediction:
            return None
        name,path,links,score = prediction
        if score<self.threshold or incomplete(question,name,path,self.phrases or {}):
            return None
        return execute(path,links,score)


@dataclass(frozen=True)
class ProgramAnswer(Verdict):
    path: tuple = ()
    entity: str = ""

    def render(self):
        return dict(super().render(),program=list(self.path),entity=self.entity)


def execute(path,links,score):
    if len(links)!=1:
        return ProgramAnswer("natural","local graph","",None,0,"multiple paths or endpoints",score,path)
    nodes = links[0]
    if len(nodes)!=len(path)+1 or len(set(nodes))!=len(nodes):
        raise ValueError("Invalid or cyclic graph path")
    proof,sources = [],[]
    for i,relation in enumerate(path):
        a,b = nodes[i:i+2]
        source = b if relation.startswith("^") else a
        sources.append("https://dbpedia.org/resource/"+quote(source.replace(" ","_"),safe="()"))
        proof.append(f"{a} [{relation}] {b}")
    text = "\n".join(proof)
    return ProgramAnswer("natural"," | ".join(sources),text,(len(text)-len(nodes[-1]),len(text)),
                         len(path),"predicted relation path in historical graph",score,path,nodes[0])
