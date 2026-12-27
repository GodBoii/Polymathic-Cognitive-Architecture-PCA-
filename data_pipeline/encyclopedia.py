"""Build a separate, source-linked local search index from a pinned Wikimedia snapshot."""
from pathlib import Path
import re
import sqlite3

import pyarrow.parquet as pq

from data_pipeline.omni_fetch import fetch


URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet"
SHA = "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"


def chunks(text):
    paragraph = ""
    for line in text.splitlines():
        line = " ".join(line.split())
        if len(line)<20:
            continue
        for sentence in re.split(r"(?<=[.!?]) +(?=[A-Z0-9])",line):
            if len(paragraph)+len(sentence)>680 and paragraph:
                yield paragraph
                paragraph = ""
            if len(sentence)<=1600:
                paragraph = (paragraph+" "+sentence).strip()
    if paragraph:
        yield paragraph


def build(root):
    root.mkdir(parents=True,exist_ok=True)
    source = fetch(URL,root/"simple.parquet",SHA)
    tmp = root/"encyclopedia.tmp"
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            DROP TABLE IF EXISTS docs;
            DROP TABLE IF EXISTS search;
            CREATE TABLE docs(id INTEGER PRIMARY KEY,title TEXT, passage TEXT,url TEXT,lead INTEGER);
            CREATE VIRTUAL TABLE search USING fts5(title,passage,content='docs',content_rowid='id',
                                                  tokenize='porter unicode61');
        """)
        count = 0
        for batch in pq.ParquetFile(source).iter_batches(batch_size=2048,columns=["title","text","url"]):
            values = []
            for row in batch.to_pylist():
                if not row["url"].startswith("https://simple.wikipedia.org/wiki/"):
                    raise ValueError("Unexpected source URL")
                for index,body in enumerate(chunks(row["text"])):
                    values.append((row["title"],body,row["url"],int(index==0)))
                count += 1
            db.executemany("INSERT INTO docs(title,passage,url,lead) VALUES (?,?,?,?)",values)
            if count%32768==0:
                print(count,flush=True)
        db.execute("INSERT INTO search(search) VALUES ('rebuild')")
        db.execute("CREATE INDEX titles ON docs(title COLLATE NOCASE)")
        db.commit()
        print(count,db.execute("SELECT count(*) FROM docs").fetchone(),flush=True)
    finally:
        db.close()
    tmp.replace(root/"encyclopedia.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
