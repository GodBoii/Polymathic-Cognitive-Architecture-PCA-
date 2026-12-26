"""Validate transitive comparisons against a local set of explicit premises."""
from collections import defaultdict, deque
import re

from model_core.reasoning import Verdict


INVERSE = {"older":"younger","taller":"shorter","larger":"smaller","heavier":"lighter",
           "earlier":"later","faster":"slower","higher":"lower"}
RELATIONS = {word:(greater,word!=greater) for greater,less in INVERSE.items() for word in (greater,less)}
EXPRESSION = "|".join(RELATIONS)


def path(graph,start,end):
    todo = deque([(start,())])
    visited = {start}
    while todo:
        node,proof = todo.popleft()
        for other,edge in graph[node].items():
            if other==end:
                return proof+(edge,)
            if other not in visited:
                todo.append((other,proof+(edge,)))
                visited.add(other)
    return ()


def compare(question,passage,source):
    query = re.fullmatch(rf"(?:who|which) is ({EXPRESSION})[,:]? (.+?) or (.+?)\??",
                         question.strip(),re.I)
    if not query:
        return None
    relation,reverse = RELATIONS[query[1].casefold()]
    graph = defaultdict(dict)
    locations = {}
    for i,clause in enumerate(re.finditer(r"[^.;\n]+",passage)):
        match = re.fullmatch(rf"\s*(.+?) is ({EXPRESSION}) than (.+?)\s*",clause[0],re.I)
        if not match:
            continue
        family,backward = RELATIONS[match[2].casefold()]
        if family!=relation:
            continue
        a,b = match[1].casefold(),match[3].casefold()
        for name,part in ((a,1),(b,3)):
            locations[name]=(clause.start()+match.start(part),clause.start()+match.end(part))
        if backward:
            a,b = b,a
        graph[a][b] = i+1
    def reject(reason):
        return Verdict("order",source,passage,None,0,reason)
    if len(locations)>128:
        return reject("too many entities")
    left,right = query[2].casefold(),query[3].casefold()
    if left==right:
        return reject("same entity")
    # A cycle anywhere in the relevant relation makes these premises inconsistent.
    if any(path(graph,node,node) for node in locations):
        return reject("inconsistent order")
    for a,b in ((left,right),(right,left)):
        proof = path(graph,a,b)
        if proof:
            return Verdict("order",source,passage,locations[b if reverse else a],len(proof),
                           "premises "+",".join(map(str,proof)))
    return reject("no connecting premises")
