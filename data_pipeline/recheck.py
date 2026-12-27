"""Build a contentless full-text index for the existing offline abstract archive."""
from pathlib import Path
import sqlite3

from data_pipeline.omni_fetch import checksum


def build(folder):
    archive = folder/"abstracts.sqlite"
    tmp = folder/"recheck.tmp"
    db = sqlite3.connect(tmp.resolve().as_uri(),uri=True)
    try:
        db.execute("ATTACH DATABASE ? AS corpus",(archive.resolve().as_uri()+"?mode=ro",))
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-96000;
            DROP TABLE IF EXISTS search;
            DROP TABLE IF EXISTS origin;
            CREATE TABLE origin(digest TEXT);
            CREATE VIRTUAL TABLE search USING fts5(title,body,content='',tokenize='porter unicode61');
        """)
        db.execute("INSERT INTO origin VALUES (?)",(checksum(archive),))
        db.execute("INSERT INTO search(rowid,title,body) SELECT rowid,title,value FROM corpus.entries")
        print("Indexed",db.execute("SELECT count(*) FROM search").fetchone(),flush=True)
        db.commit()
    finally:
        db.close()
    tmp.replace(folder/"recheck.sqlite")


if __name__=="__main__":
    build(Path("train/runs/library"))
