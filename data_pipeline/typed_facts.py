"""Local, title-indexed DBpedia statements. Preserve predicates and competing objects."""
import bz2
from pathlib import Path
import re
import sqlite3

from data_pipeline.omni_fetch import fetch

URL = "https://downloads.dbpedia.org/2016-10/core-i18n/en/mappingbased_objects_en.ttl.bz2"
SHA = "a5811aa5a6bea87e7e75db3f3ef7a9ce55e588dc61f72fec5c920b718f9c5953"
KINDS = frozenset("""birthPlace deathPlace spouse parent child almaMater occupation nationality
capital country currency language officialLanguage location headquarters foundingPerson founder
author writer director producer musicComposer starring artist musicalArtist recordLabel
developer publisher creator genre manufacturer owner successor predecessor designer
basedOn composer knownFor field instrument""".split())
TRIPLE = re.compile(rb"<http://dbpedia.org/resource/([^>]+)> <http://dbpedia.org/ontology/(\w+)> <http://dbpedia.org/resource/([^>]+)> \.")


def key(name):
    return " ".join(re.findall(r"\w+",re.sub(r" \([^()]+\)$","",name).casefold()))


def statements(lines):
    for line in lines:
        m = TRIPLE.fullmatch(line.rstrip())
        if m and (kind:=m[2].decode()) in KINDS:
            a,b = (m[i].decode().replace("_"," ") for i in (1,3))
            if a!=b and not any(c in a+b for c in ("\\","__","#")) and (k:=key(a)):
                yield k,a,kind,b


def build(folder):
    folder.mkdir(exist_ok=True,parents=True)
    path = fetch(URL,folder/"objects.ttl.bz2",SHA)
    tmp = folder/"typed.tmp"
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-100000;
            DROP TABLE IF EXISTS facts;
            CREATE TABLE facts(key TEXT,subject TEXT,kind TEXT,object TEXT);
        """)
        with bz2.open(path) as stream:
            db.executemany("INSERT INTO facts VALUES (?,?,?,?)",statements(stream))
        db.execute("CREATE INDEX by_title ON facts(key)")
        db.commit()
        print(db.execute("SELECT count(*) FROM facts").fetchone())
        print(dict(db.execute("SELECT kind,count(*) FROM facts GROUP BY kind")))
    finally:
        db.close()
    tmp.replace(folder/"typed.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
