"""Answer bounded relation queries by following source-backed directed edges."""
from collections import defaultdict
import re

from model_core.reasoning import Verdict


class FactGraph:
    def __init__(self,edges):
        self.resolve = None
        self.edges = defaultdict(dict)
        for subject,relation,obj,proof,url in edges:
            self.edges[subject.casefold(),relation][obj.casefold()] = (obj,proof,url)

    def follow(self,subject,relations):
        proof = []
        sources = []
        seen = {subject.casefold()}
        for relation in relations:
            key = subject.casefold(),relation
            if self.resolve and relation=="located_in" and key not in self.edges:
                found = {}
                for a,k,b,sentence,url in self.resolve(subject):
                    if (a.casefold(),k)!=key or not sentence.endswith(b) or not url:
                        raise ValueError("Invalid acquired evidence")
                    found[b.casefold()] = b,sentence,url
                if found:
                    self.edges[key] = found
            options = self.edges.get(key,{})
            if not options:
                return None
            if len(options)!=1:
                return Verdict("graph","index","",None,len(proof),"conflicting sources")
            subject,sentence,url = next(iter(options.values()))
            if subject.casefold() in seen:
                return Verdict("graph","index","",None,len(proof),"cyclic evidence")
            seen.add(subject.casefold())
            sources.append(url)
            proof.append(sentence)
        text = "\n".join(proof)
        if not text.endswith(subject):
            raise ValueError("Evidence has no matching endpoint")
        return Verdict("graph"," | ".join(sources),text,(len(text)-len(subject),len(text)),
                       len(proof),"linked source statements")

    def location_choice(self,subject,left,right):
        """Try both geographic relations at each hop. A missing path proves nothing."""
        choices = {left.casefold(),right.casefold()}
        if len(choices)!=2:
            return None
        paths = [()]
        matches = {}
        for _ in range(3):
            pending = []
            for prefix in paths:
                for relation in ("located_in","capital_of"):
                    path = prefix+(relation,)
                    verdict = self.follow(subject,path)
                    if verdict is None:
                        continue
                    if not verdict.bounds:
                        return verdict
                    endpoint = verdict.render()["answer"].casefold()
                    if endpoint in choices:
                        matches.setdefault(endpoint,verdict)
                    pending.append(path)
            paths = pending
        if len(matches)==1:
            return next(iter(matches.values()))
        reason = "conflicting alternatives" if matches else "no verified alternative"
        return Verdict("graph","index","",None,0,reason)

    def plan(self,question):
        q = question.strip().rstrip("?")
        if self.resolve:
            choice = re.fullmatch(r"is (.{1,120}?) in (.{1,120}?) or (.{1,120})",q,re.I)
            if choice:
                return self.location_choice(*choice.groups())
        patterns = [
            (r"where was (.+) born",("born_in",)),
            (r"where did (.+) die",("died_in",)),
            (r"who founded (.+)",("founded_by",)),
            (r"who directed (.+)",("directed_by",)),
            (r"who wrote (.+)",("written_by",)),
            (r"where is (.+) located",("located_in",)),
            (r"what is (.+) the capital of",("capital_of",)),
            (r"where is the birthplace of (.+) located",("born_in","located_in")),
            (r"what is the birthplace of (.+) the capital of",("born_in","capital_of")),
            (r"what is the place where (.+) died the capital of",("died_in","capital_of"))]
        for pattern,relations in sorted(patterns,key=lambda pair:-len(pair[1])):
            match = re.fullmatch(pattern,q,re.I)
            if match:
                return self.follow(match[1],relations)
        return None
