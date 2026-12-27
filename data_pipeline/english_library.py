"""Index English article openings separately so the original benchmark remains reproducible."""
from itertools import islice
from pathlib import Path
import sqlite3

import pyarrow.parquet as pq

from data_pipeline.encyclopedia import chunks
from data_pipeline.omni_fetch import fetch

BASE = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
        "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/")
SHARDS = (
    "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677",
    "6cd57a5825312ca966313d4a1b614690b5c4fb53cee9b124bc0e999977eb36cf",
    "b18674f163d4f106e43396fd58412a79b80a418c72bb728c20af439e7ca4d5b7",
)


def records(source):
    for batch in pq.ParquetFile(source).iter_batches(batch_size=512,columns=["title","text","url"]):
        for row in batch.to_pylist():
            if not row["url"].startswith("https://en.wikipedia.org/wiki/"):
                raise ValueError("Unexpected source")
            for index,body in enumerate(islice(chunks(row["text"]),3)):
                yield row["title"],body,row["url"],int(index==0)


def build(folder):
    folder.mkdir(exist_ok=True,parents=True)
    tmp = folder/"english.tmp"
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            DROP TABLE IF EXISTS docs;
            DROP TABLE IF EXISTS search;
            CREATE TABLE docs(id INTEGER PRIMARY KEY,title TEXT,passage TEXT,url TEXT,lead INTEGER);
            CREATE VIRTUAL TABLE search USING fts5(title,passage,content='docs',content_rowid='id',
                                                  tokenize='porter unicode61');
        """)
        for i,digest in enumerate(SHARDS):
            path = fetch(BASE+f"train-{i:05d}-of-00041.parquet",folder/f"english{i}.parquet",digest)
            db.executemany("INSERT INTO docs(title,passage,url,lead) VALUES (?,?,?,?)",records(path))
            print(i,db.execute("SELECT sum(lead),count(*) FROM docs").fetchone(),flush=True)
        db.execute("CREATE INDEX titles ON docs(title COLLATE NOCASE)")
        db.execute("INSERT INTO search(search) VALUES ('rebuild')")
        db.commit()
    finally:
        db.close()
    tmp.replace(folder/"english.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
