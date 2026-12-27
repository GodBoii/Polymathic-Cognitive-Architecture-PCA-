"""Learn location predicates from article leads using geographic targets as weak labels."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

from data_pipeline.relations import NAME
from model_core.library import open_index


# Only the destination article provides the weak label. The phrase is the input.
GEO = re.compile(r"\b(?:country|city|state|region|province|county|district|department|"
                 r"municipality|town|village|island|continent|territory|prefecture|canton)\b")
CLAUSE = re.compile(r" (?P<link>is (?:a|an|the) (?:[a-z-]+ ){1,5}in) (?:the )?"
                    rf"(?P<target>{NAME})(?=[.,;]|$)")
BLOCK = {"not","never","no","formerly","once","fictional","set","film","novel","character",
         "which","that","plays","lives","played","based","appears","appearing","born","died","held","used","written","made"}


def candidate(title,text):
    if not text.startswith(title):
        return None
    match = CLAUSE.match(text,len(title))
    if not match or BLOCK.intersection(match["link"].split()):
        return None
    target = match["target"]
    if len(target)<3 or target==title or {"of","the","and"}.intersection(target.split()[-1:]) or " and " in target:
        return None
    return match["link"],target,text[:match.end()]


def geographic(text):
    lead = re.sub(r"\([^()]*\)","",text[:400])
    return bool(GEO.search(re.split(r"[.;]",lead,maxsplit=1)[0][:220]))


def collect(db):
    places = set()
    leads = set()
    rows = []
    for title,text in db.execute("SELECT title,passage FROM docs WHERE lead=1"):
        key = title.casefold()
        leads.add(key)
        if geographic(text):
            places.add(key)
        item = candidate(title,text)
        if item:
            rows.append((title,*item[:2]))
    for subject,link,target in rows:
        key = target.casefold()
        if key in leads:
            yield subject,link,key,key in places


def held(subject):
    return hashlib.sha256(subject.casefold().encode()).digest()[0]<51


def fit(rows):
    counts = defaultdict(Counter)
    for subject,link,key,positive in rows:
        if not held(subject):
            counts[link][positive] += 1
    return sorted(link for link,c in counts.items() if c[True]>=20 and c[True]>=4*c[False])


def acquire(db,subject,links):
    """Resolve a gap from a title-matched source, requiring an indexed destination."""
    rows = db.execute("SELECT title,passage,url FROM docs WHERE title=? COLLATE NOCASE AND lead=1",
                      (subject,))
    for title,text,url in rows:
        item = candidate(title,text)
        if not item or item[0] not in links:
            continue
        _,target,proof = item
        destination = db.execute("SELECT passage FROM docs WHERE title=? COLLATE NOCASE AND lead=1",
                                 (target,)).fetchall()
        if len(destination)==1 and geographic(destination[0][0]):
            yield title,"located_in",target,proof,url


if __name__=="__main__":
    db = open_index(Path("train/runs/library/encyclopedia.sqlite"))
    try:
        rows = list(collect(db))
        links = fit(rows)
        test = [row for row in rows if held(row[0])]
        chosen = [row for row in test if row[1] in links]
        print(json.dumps(dict(rows=len(rows),links=links,held=len(test),accepted=len(chosen),
                              positive=sum(r[3] for r in chosen),base=sum(r[3] for r in test))))
    finally:
        db.close()
