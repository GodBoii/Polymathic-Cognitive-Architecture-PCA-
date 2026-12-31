"""Coordinate native program execution and selective search on local snapshots."""
import json
import re
from pathlib import Path

import torch

from data_pipeline.native_facts import claims
from model_core.native_paths import Facts,LOCAL
from model_core.native_policy import route
from model_core.native_reader import Native
from model_core.native_votes import restore as load_votes
from model_core.program_induction import Compiler
from model_core.rediscovery import Expansion,alternatives
from model_core.retry_policy import recover,restore


class ExploringFacts(Facts):
    """Try finding an unresolved link in the local abstract archive at execution time."""
    def __init__(self,root,archive):
        super().__init__(root)
        self.archive = archive

    def links(self,subject,field,exact):
        known = list(super().links(subject,field,exact))
        if known or field not in LOCAL:
            yield from known
            return
        from urllib.parse import quote
        for title,text in self.archive.entries(subject):
            if title.casefold()!=subject.casefold() or (exact and title!=subject):
                continue
            for kind,value,proof in claims(title,text):
                if kind==LOCAL[field]:
                    url = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
                    yield title,value,proof,url


def program_answer(q,compiler,facts):
    if re.search(r"\b(not|except|never|latest|current|currently|now|today|yesterday)\b",q,re.I):
        return dict(answer=None,reason="unsupported time or negation")
    plan = compiler.compile(q)
    if plan:
        result = facts.execute(plan)
        if len(plan.steps)>1 or result["reason"]!="missing link":
            return dict(result,program=list(plan.steps),anchor=plan.subject)
    return route(q,facts)


class Discovery:
    def __init__(self,root=Path("train/runs")):
        folder = root/"native"
        self.voter,_ = load_votes(folder)
        self.initial = json.loads((folder/"budget.json").read_text())["threshold"]
        self.net,self.cutoff = restore(folder)
        self.compiler = Compiler.restore(folder/"compiler.pt")
        self.native = Native(root,"cuda" if torch.cuda.is_available() else "cpu")
        self.engine = Expansion(root/"library")
        self.facts = ExploringFacts(root,self.engine.archive)

    def close(self):
        self.facts.close()
        self.engine.close()
        self.native.close()

    def answer(self,q):
        if not q.strip() or len(q)>400:
            raise ValueError("Expected a short nonempty question")
        structured = program_answer(q,self.compiler,self.facts)
        if structured is not None:
            return structured
        trace = self.native.trace(q)
        queries = alternatives(q,trace)
        def fetch(action):
            return self.engine.collect(self.native,q,trace,action,queries[action])
        result = recover(trace,self.voter,self.net,self.cutoff,self.initial,fetch,queries)
        for item in result.get("recovery",{}).get("attempts",[]):
            item["queries"] = queries[item["action"]]
        if result.get("source","").startswith("https://dbpedia.org/"):
            result["abstract_span"] = result.pop("article_span")
        return result
