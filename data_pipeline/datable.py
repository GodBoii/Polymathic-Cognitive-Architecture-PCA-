"""Store exact dated statements separately so conflicts and missing values remain visible."""
import bz2
from datetime import date
import json
from pathlib import Path
import re
import sqlite3

from data_pipeline.omni_fetch import fetch
from data_pipeline.typed_facts import key

URL = "https://downloads.dbpedia.org/2016-10/core-i18n/en/mappingbased_literals_en.ttl.bz2"
SHA = "0d0d6b55b240758075bb74b6c0f5144e2319f3dbf17a452f780fd43356f5d518"
PATTERN = re.compile(rb'<http://dbpedia\.org/resource/([^>]+)> <http://dbpedia\.org/ontology/(birthDate|deathDate|foundingDate|releaseDate|birthName)> "([^"\\]+)"(@en|\^\^<http://www\.w3\.org/2001/XMLSchema#date>) \.')


def records(lines):
    for line in lines:
        m = PATTERN.fullmatch(line.rstrip())
        if not m:
            continue
        name = m[1].decode().replace("_"," ")
        field,value = m[2].decode(),m[3].decode()
        if field=="birthName":
            if m[4]!=b"@en" or len(value)>100 or not value.strip():
                continue
        else:
            if m[4]==b"@en" or len(value)!=10:
                continue
            try:
                if date.fromisoformat(value).isoformat()!=value:
                    continue
            except ValueError:
                continue
        yield key(name),name,field,value


def build(folder):
    source = fetch(URL,folder/"literals.ttl.bz2",SHA)
    tmp = folder/"dates_index.tmp"
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            DROP TABLE IF EXISTS facts;
            CREATE TABLE facts(key TEXT,subject TEXT,kind TEXT,object TEXT);
        """)
        with bz2.open(source) as f:
            db.executemany("INSERT INTO facts VALUES(?,?,?,?)",records(f))
        db.execute("CREATE INDEX by_title ON facts(key,kind)")
        db.commit()
        print(json.dumps(dict(db.execute("SELECT kind,count(*) FROM facts GROUP BY kind"))))
    finally:
        db.close()
    tmp.replace(folder/"dates_index.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
