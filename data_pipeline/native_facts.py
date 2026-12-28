"""Acquire provenance-bearing claims from local article leads. Preserve disagreements."""
from pathlib import Path
import re
import sqlite3
import tempfile

import pyarrow.parquet as pq

from data_pipeline.english_library import SHARDS
from data_pipeline.encyclopedia import SHA
from data_pipeline.omni_fetch import checksum
from data_pipeline.relations import NAME,extract
from model_core.biography import DATES,parse


CREDIT = re.compile(rf"\b(directed|written) by ({NAME})(?=[.,;]|$)")


def claims(title,body):
    text = body[:1200].split("\n")[0]
    name = re.sub(r" \([^()]*\)$","",title)
    if len(name)<2 or not text.startswith(name+" "):
        return
    for a,k,b,proof in extract(text):
        if a==name:
            yield k,b,proof
    if text.startswith(name+" ("):
        pair = DATES.match(text,len(name)+1)
        if pair and re.match(r" (is|was) (an?|the) ",text[pair.end():]):
            try:
                born = parse(pair[1])
                died = parse(pair[2]) if pair[2] else None
            except ValueError:
                return
            # Both local Wikipedia snapshots are from November 2023.
            if born.isoformat()>"2023-11-01" or (died and died.isoformat()>"2023-11-01"):
                return
            if died and (died<born or died.year-born.year>125):
                return
            yield "birth_year",str(born.year),text[:pair.end()]
            if died:
                yield "death_year",str(died.year),text[:pair.end()]
    lead = re.split(r"(?<=[.!?]) +",text,maxsplit=1)[0]
    if not re.match(r" (?:is|was) (?:a|an|the) ",lead[len(name):]):
        return
    for match in CREDIT.finditer(lead):
        before = lead[len(name):match.start()]
        if re.search(r"[,;]|\b(?:not|based|starring|which|who|adapted|sequel|remake)\b",before,re.I):
            continue
        if not re.search(r"\b(?:film|novel|book|series|song|play)\b",before):
            continue
        if " and " not in match[2] and match[2]!=name:
            yield match[1]+"_by",match[2],lead


def build(root):
    (root/"native").mkdir(exist_ok=True)
    folder = root/"library"
    files = [(folder/"simple.parquet",SHA)]
    files.extend((folder/f"english{i}.parquet",digest) for i,digest in enumerate(SHARDS))
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging)/"facts.sqlite"
        db = sqlite3.connect(tmp)
        try:
            db.execute("""CREATE TABLE facts(subject TEXT COLLATE NOCASE,kind TEXT,value TEXT,
                       proof TEXT,url TEXT,UNIQUE(subject,kind,value,url))""")
            for path,digest in files:
                if checksum(path)!=digest:
                    raise ValueError("Source changed")
                for batch in pq.ParquetFile(path).iter_batches(batch_size=1024,columns=["title","text","url"]):
                    for title,body,url in zip(*(c.to_pylist() for c in batch.columns)):
                        for key,value,proof in claims(title,body):
                            db.execute("INSERT OR IGNORE INTO facts VALUES (?,?,?,?,?)",
                                       (title,key,value,proof,url))
                print(path.name,db.total_changes,flush=True)
            db.commit()
            print(db.execute("SELECT kind,count(*) FROM facts GROUP BY kind").fetchall())
        finally:
            db.close()
        tmp.replace(root/"native/facts.sqlite")


if __name__=="__main__":
    build(Path("train/runs"))
