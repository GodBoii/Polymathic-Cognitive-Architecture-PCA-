"""Resolve two credit paths independently before comparing their dated endpoints."""
from datetime import date
import re

from model_core.loop_query import LoopResult

ROLES = {"director":"director","composer":"musicComposer","author":"author",
         "producer":"producer","creator":"creator"}
ROLE = "|".join(ROLES)
SIDE = re.compile(rf"(?:the )?({ROLE}) of (.+)",re.I)


def compare_births(loop,typed,question,adaptive=False):
    match = re.fullmatch(r"who was born (earlier|first|later)[,:]? (.+)",question.strip().rstrip("?"),re.I)
    if not match:
        return None
    parts = re.split(rf" or (?=(?:the )?(?:{ROLE}) of )",match[2],flags=re.I)
    if len(parts)!=2:
        return None
    pair = [SIDE.fullmatch(part) for part in parts]
    if not all(pair):
        return None
    paths = [loop.plan(typed,f"What is the birth date of the {side[1]} of {side[2]}?",adaptive)
             for side in pair]
    sources = " | ".join(dict.fromkeys(url for p in paths if p for url in p.source.split(" | ")))
    proof = "\n".join(p.evidence for p in paths if p)
    steps = sum(p.steps for p in paths if p)
    passes = sum(p.passes for p in paths if p)
    def result(reason,bounds=None):
        return LoopResult("loop",sources,proof,bounds,steps+int(bounds is not None),reason,None,passes,
                          tuple(p.program for p in paths if p),("resolve both paths","compare birth dates"))
    for side,path in zip(pair,paths):
        if not path or not path.bounds:
            return result("unresolved comparison: "+(path.reason if path else "unrecognized title"))
        if path.program!=(ROLES[side[1].casefold()],"birthDate") or len(path.facts)!=2:
            return result("inconsistent comparison program")
        if path.facts[0][2]!=path.facts[1][0]:
            return result("intermediate identity mismatch")
    names = [p.facts[1][0] for p in paths]
    dates = [date.fromisoformat(p.facts[1][2]) for p in paths]
    if names[0]==names[1] or dates[0]==dates[1]:
        return result("same person or equal dates")
    index = int((dates[0]<dates[1])==(match[1].casefold()=="later"))
    offset = len(paths[0].evidence)+1 if index else 0
    pos = offset+paths[index].evidence.rindex(names[index]+" [birthDate]")
    return result("compared two verified historical paths",(pos,pos+len(names[index])))
