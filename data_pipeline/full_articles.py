"""Index complete local Wikipedia records without changing the earlier lead indexes."""
from pathlib import Path
import sqlite3
import tempfile

import pyarrow.parquet as pq

from data_pipeline.encyclopedia import SHA
from data_pipeline.english_library import SHARDS
from data_pipeline.omni_fetch import checksum


def build(folder):
    files = [(folder/"simple.parquet",SHA)]
    files.extend((folder/f"english{i}.parquet",digest) for i,digest in enumerate(SHARDS))
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        path = Path(staging)/"articles.sqlite"
        db = sqlite3.connect(path)
        try:
            db.executescript("""
                PRAGMA journal_mode=OFF;
                PRAGMA synchronous=OFF;
                PRAGMA cache_size=-128000;
                CREATE TABLE docs(id INTEGER PRIMARY KEY,title TEXT,body TEXT,url TEXT);
                CREATE TABLE sources(name TEXT PRIMARY KEY,digest TEXT);
                CREATE VIRTUAL TABLE search USING fts5(title,body,content='docs',content_rowid='id',
                                                       detail=column,tokenize='unicode61');
            """)
            for source,digest in files:
                if checksum(source)!=digest:
                    raise ValueError(f"Unexpected snapshot {source.name}")
                db.execute("INSERT INTO sources VALUES (?,?)",(source.name,digest))
                for batch in pq.ParquetFile(source).iter_batches(batch_size=1024,columns=["title","text","url"]):
                    db.executemany("INSERT INTO docs(title,body,url) VALUES (?,?,?)",
                                   zip(*(c.to_pylist() for c in batch.columns)))
                print(source.name,db.execute("SELECT count(*) FROM docs").fetchone(),flush=True)
            db.execute("CREATE INDEX titles ON docs(title COLLATE NOCASE)")
            db.execute("INSERT INTO search(search) VALUES ('rebuild')")
            db.execute("INSERT INTO search(search,rank) VALUES ('integrity-check',1)")
            db.commit()
        finally:
            db.close()
        path.replace(folder/"articles.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
