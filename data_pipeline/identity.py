"""Build local alias and abstract indexes from a matched historical DBpedia release."""
import argparse
import bz2
import json
from pathlib import Path
import re
import sqlite3

from data_pipeline.omni_fetch import fetch
from data_pipeline.typed_facts import key

BASE = "https://downloads.dbpedia.org/2016-10/core-i18n/en/"
FILES = {
    "abstracts":("short_abstracts","5f5211880d80d4daef9eb7a090e5f3a6cdccd4c03131def041288658e8574767"),
    "aliases":("transitive_redirects","11ddf8bc1868cf4f174bc52593e13a57b75e93180d38111f664a4ca603a1d65f"),
}
PREFIX = rb"<http://dbpedia\.org/resource/([^>]+)> "
REDIRECT = re.compile(PREFIX+rb"<http://dbpedia\.org/ontology/wikiPageRedirects> "+PREFIX+rb"\.")
ABSTRACT = re.compile(PREFIX+rb'<http://www\.w3\.org/2000/01/rdf-schema#comment> (".*")@en \.')


def records(lines,kind):
    pattern = REDIRECT if kind=="aliases" else ABSTRACT
    for line in lines:
        match = pattern.fullmatch(line.rstrip())
        if not match:
            continue
        name = match[1].decode().replace("_"," ")
        if "\\" in name or "#" in name:
            continue
        if kind=="aliases":
            target = match[2].decode().replace("_"," ")
            if name==target or "\\" in target or "#" in target:
                continue
            yield name.casefold(),name,target
        else:
            body = json.loads(match[2])
            if body and (title:=key(name)):
                yield title,name,body


def build(folder,kind):
    folder.mkdir(parents=True,exist_ok=True)
    source,digest = FILES[kind]
    path = fetch(BASE+source+"_en.ttl.bz2",folder/(source+".bz2"),digest)
    tmp = folder/(kind+".tmp")
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-64000;
            DROP TABLE IF EXISTS entries;
            CREATE TABLE entries(key TEXT,title TEXT,value TEXT);
        """)
        with bz2.open(path) as f:
            db.executemany("INSERT INTO entries VALUES (?,?,?)",records(f,kind))
        print(kind,db.total_changes,flush=True)
        db.execute("CREATE INDEX by_name ON entries(key)")
        db.commit()
    finally:
        db.close()
    tmp.replace(folder/(kind+".sqlite"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind",choices=FILES)
    build(Path("train/runs/library"),parser.parse_args().kind)
