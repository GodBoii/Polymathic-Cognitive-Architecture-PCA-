"""Mine natural clauses from local snapshots with exact DBpedia subject/object alignment."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import re

from data_pipeline.knowledge import split
from data_pipeline.typed_facts import key
from model_core.library import open_index


NAME = re.compile(r"(?<!\w)[A-Z][\w'’-]+(?: (?:[A-Z][\w'’-]+|of|the)){0,5}(?!\w)")


def find_mentions(text):
    for hit in NAME.finditer(text):
        if hit.group() not in {"The","He","She","They","It","In","After","This"}:
            yield hit.span()


def align(title,body,pairs):
    known = defaultdict(set)
    for field,value in pairs:
        name = re.sub(r" \([^()]*\)$","",value)
        if len(name)>2 and key(name)!=key(title):
            known[name].add(field)
    hits = []
    for name,kinds in known.items():
        if len(kinds)==1:
            match = re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)",body)
            if match:
                hits.append((*match.span(),next(iter(kinds))))
    if not hits:
        return
    for lo,hi,k in hits:
        yield lo,hi,k
    for lo,hi in find_mentions(body):
        if key(body[lo:hi])==key(title) or any(lo<b and hi>a for a,b,_ in hits):
            continue
        yield lo,hi,"unknown"
        break


def build(root):
    folder = root/"native"
    archive = open_index(root/"library/abstracts.sqlite")
    graph = open_index(root/"library/typed.sqlite")
    counts = Counter()
    seen = set()
    skip = {s for name in ("blind","check") for _,_,s in
            json.loads((folder/f"web-{name}.json").read_text(encoding="utf8"))}
    rng = random.Random(317)
    try:
        path = folder/"clauses.jsonl"
        with path.with_suffix(".tmp").open("w",encoding="utf8") as out:
            # Sample contiguous blocks across the index, avoiding a single alphabetic prefix.
            length = graph.execute("SELECT max(rowid) FROM facts").fetchone()[0]
            for start in rng.sample(range(1,length-2000,2000),180):
                names = graph.execute("SELECT DISTINCT key FROM facts WHERE rowid BETWEEN ? AND ?",
                                      (start,start+1999))
                for name, in names:
                    if name in seen or name in skip:
                        continue
                    seen.add(name)
                    records = archive.execute("SELECT title,value FROM entries WHERE key=? LIMIT 2",(name,)).fetchall()
                    if len(records)!=1:
                        continue
                    title,body = records[0]
                    pairs = graph.execute("SELECT kind,object FROM facts WHERE key=? AND subject=?",(name,title))
                    for lo,hi,k in align(title,body[:800],pairs):
                        part = split(name)
                        if counts[part,k]>=1500:
                            continue
                        counts[part,k] += 1
                        print(json.dumps([part,title,body[:800],lo,hi,k]),file=out)
                if sum(counts.values())>=25000:
                    break
            print("subjects scanned",len(seen),"examples",sum(counts.values()),flush=True)
        path.with_suffix(".tmp").replace(path)
    finally:
        graph.close()
        archive.close()


if __name__=="__main__":
    build(Path("train/runs"))
