"""Bounded symbolic workspace for explicit containment chains and conflicting facts."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Verdict:
    method: str
    source: str
    evidence: str
    bounds: tuple[int,int] | None
    steps: int
    reason: str
    score: float | None = None

    def render(self):
        value = None
        if self.bounds is not None:
            start,end = self.bounds
            if not 0 <= start < end <= len(self.evidence):
                raise ValueError("Invalid evidence pointer")
            value = self.evidence[start:end]
        return dict(answer=value,method=self.method,source=self.source,steps=self.steps,
                    decision=self.reason,score=self.score,span=self.bounds)


def chain(question, passage, source):
    """Resolve explicit 'A is in B' statements when the question asks for an outer container."""
    match = re.fullmatch(r"(?i)what is the outermost container of (.+?)\??", question.strip())
    if not match:
        return None
    edges = {}
    for line in re.finditer(r"(?i)(?:^|[.;\n])\s*([^.;\n]+?) is (?:inside|in) ([^.;\n]+?)(?=[.;\n]|$)", passage):
        key = line[1].strip().casefold()
        edges.setdefault(key,{})[line[2].strip().casefold()] = line.span(2)
    node = match[1].strip().casefold()
    seen = set()
    pointer = None
    while node in edges:
        if node in seen or len(edges[node])!=1 or len(seen)>=16:
            return Verdict("containment",source,passage,None,len(seen),"ambiguous, cyclic or too deep")
        seen.add(node)
        node,pointer = next(iter(edges[node].items()))
    return Verdict("containment",source,passage,pointer,len(seen),
                   "chain checked" if pointer else "missing relation")


def conflict(question, passage):
    """Conservative guard for repeated birth-place and birth-year assertions."""
    match = re.fullmatch(r"(?i)(where|when) was (.+?) born\??",question.strip())
    if not match:
        return False
    prefix = r"\b"+re.escape(match[2])+r"\s+was\s+born\s+"
    suffix = r"in\s+([^.,;\n]+?)(?=\s+in\s+\d|[.,;\n]|$)" if match[1].lower()=="where" else r"[^.;\n]*?\b(\d{4})\b"
    return len({s.casefold().strip() for s in re.findall(prefix+suffix,passage,re.I)})>1


def supports_relation(question, passage, bounds):
    """Require explicit subject, positive predicate and candidate in the same clause."""
    q = question.strip().rstrip("?").casefold()
    patterns = (
        (r"(where|when) was (.+?) (born|founded|built|established|created|invented)",
         r"\b{subject}\s+was\s+{verb}\s+"),
        (r"(where|when) did (.+?) (die|live|work|study|move|arrive)",
         r"\b{subject}\s+{verb}\s+"),
    )
    past = dict(die="died",live="lived",work="worked",study="studied",move="moved",arrive="arrived")
    for pattern,template in patterns:
        match = re.fullmatch(pattern,q)
        if not match:
            continue
        kind,subject,verb = match.groups()
        start,end = bounds
        candidate = passage[start:end]
        if kind=="where" and not any(c.isalpha() for c in candidate):
            return False
        if kind=="when" and not re.search(r"\d|century|year|month|week|day",candidate,re.I):
            return False
        prefix = template.format(subject=re.escape(subject),verb=past.get(verb,verb))
        for hit in re.finditer(prefix,passage[:start],re.I):
            between = passage[hit.end():start]
            if re.search(r"[.;!?\n]|\b(?:but|not|never|and|later|before|after)\b",between,re.I):
                continue
            if len(between.split())<=8:
                return True
        return False
    return True
