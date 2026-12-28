"""Index the complete local DBpedia object-predicate vocabulary in both directions."""
import bz2
from pathlib import Path
import sqlite3

from data_pipeline.omni_fetch import fetch
from data_pipeline.typed_facts import URL,SHA,TRIPLE


def extract(lines):
    for line in lines:
        m = TRIPLE.fullmatch(line.rstrip())
        if not m:
            continue
        subject,kind,obj = (value.decode().replace("_"," ") for value in m.groups())
        if subject==obj or any(c in subject+obj for c in ("\\","#","  ")):
            continue
        yield subject,kind,obj


def build(folder):
    folder.mkdir(exist_ok=True,parents=True)
    source = fetch(URL,folder/"objects.ttl.bz2",SHA)
    tmp = folder/"open_relations.tmp"
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-120000;
            DROP TABLE IF EXISTS edges;
            CREATE TABLE edges(subject TEXT,kind TEXT,object TEXT);
        """)
        with bz2.open(source) as f:
            db.executemany("INSERT INTO edges VALUES (?,?,?)",extract(f))
        print("Edges",db.total_changes,flush=True)
        db.execute("CREATE INDEX outgoing ON edges(subject COLLATE NOCASE,kind)")
        db.execute("CREATE INDEX incoming ON edges(object COLLATE NOCASE,kind)")
        db.commit()
        print("Distinct predicates",db.execute("SELECT count(DISTINCT kind) FROM edges").fetchone()[0])
    finally:
        db.close()
    tmp.replace(folder/"open_relations.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
