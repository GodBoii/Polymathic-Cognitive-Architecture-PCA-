"""Read only annotated linear ontology paths from LC-QuAD. Never execute source query text."""
import json
import re
from urllib.parse import unquote

from data_pipeline.omni_fetch import fetch


BASE = "https://raw.githubusercontent.com/AskNowQA/LC-QuAD/data/"
DIGEST = {"train":"91f47ced1e4a7a5771f8523dfeac587db0788429574225af17a5018a6fef4b0f",
          "test":"09aaa6c6ab835aeb389efc3d9944270dcedd322dadd31bd9aab7c7763f08722e"}
NODE = r"(?:\?\w+|<http://dbpedia\.org/resource/[^>]+>)"
TRIPLE = re.compile(rf"({NODE})\s+<http://dbpedia\.org/ontology/(\w+)>\s+({NODE})")
WORDS = re.compile(r"\w+",re.UNICODE)


def tokens(text):
    return WORDS.findall(text.casefold())


def parse(query):
    match = re.fullmatch(r"\s*SELECT\s+(?:DISTINCT\s+)?(\?\w+)\s+WHERE\s*\{([^{}]+)\}\s*",query,re.I)
    if not match or TRIPLE.sub("",match[2]).replace(".","").strip():
        return None
    edges = TRIPLE.findall(match[2])
    subjects = {v for a,_,b in edges for v in (a,b) if not v.startswith("?")}
    if len(subjects)!=1 or not 1<=len(edges)<=3:
        return None
    start = node = subjects.pop()
    path = []
    visited = {node}
    while edges:
        choices = [edge for edge in edges if node in (edge[0],edge[2])]
        if len(choices)!=1:
            return None
        a,k,b = choices[0]
        edges.remove(choices[0])
        path.append(k if a==node else "^"+k)
        node = b if a==node else a
        if node in visited:
            return None
        visited.add(node)
    if node!=match[1]:
        return None
    return unquote(start.removeprefix("<http://dbpedia.org/resource/")[:-1]).replace("_"," "),tuple(path)


def mask(text,title):
    words = tokens(text)
    for name in (title,re.sub(r" \([^()]+\)$","",title)):
        span = tokens(name)
        if not span:
            continue
        for i in range(len(words)-len(span)+1):
            if words[i:i+len(span)]==span:
                return words[:i]+["entity"]+words[i+len(span):]
    return None


def load(folder,part):
    filename = part+"-data.json"
    path = fetch(BASE+filename,folder/filename,DIGEST[part])
    for record in json.loads(path.read_text(encoding="utf8")):
        program = parse(record["sparql_query"])
        if program:
            name,relations = program
            question = record["corrected_question"]
            masked = mask(question,name)
            if masked and len(masked)<=40:
                yield question,name,masked,relations
