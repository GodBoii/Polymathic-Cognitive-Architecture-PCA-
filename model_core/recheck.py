"""Second-pass search for evidence outside title-matched articles."""
from urllib.parse import quote

from data_pipeline.omni_fetch import checksum
from model_core.contrast import stem
from model_core.library import open_index,terms
from model_core.researcher import usable

VERBS = set("""played plays play sang sings sing wrote written directed voiced voice song movie
film show released release come came happen happened series tv year original character""".split())


def open_search(folder):
    db = open_index(folder/"recheck.sqlite")
    if db.execute("SELECT digest FROM origin").fetchone()!=(checksum(folder/"abstracts.sqlite"),):
        db.close()
        raise ValueError("Rebuild the abstract search index for the current archive")
    return db


def acquire(search,archive,question,previous):
    query = terms(question)[:12]
    anchors = [t for t in query if t not in VERBS]
    if len(anchors)<2:
        return []
    clauses = [query,anchors]
    if len(anchors)>3:
        clauses += [anchors[:-1],anchors[1:]]
    seen = {doc["source"] for doc in previous}
    wanted = set(map(stem,query))
    hits = []
    for words in dict.fromkeys(map(tuple,clauses)):
        expr = " AND ".join(f'"{t}"' for t in words)
        ids = search.execute("SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 12",(expr,))
        for index, in ids:
            title,text = archive.execute("SELECT title,value FROM entries WHERE rowid=?",(index,)).fetchone()
            url = "https://dbpedia.org/resource/"+quote(title.replace(" ","_"),safe="()")
            if url in seen:
                continue
            seen.add(url)
            matched = wanted.intersection(map(stem,terms(title+" "+text)))
            coverage = len(matched)/len(wanted)
            rank = coverage+.1*len(matched.intersection(map(stem,terms(title))))/len(wanted)
            hits.append(dict(title=title,context=text,source=url,coverage=coverage,
                             rank=rank,recheck=True))
        if len(hits)>=5:
            break
    return sorted(usable(question,hits),key=lambda d:-d["rank"])[:5]
