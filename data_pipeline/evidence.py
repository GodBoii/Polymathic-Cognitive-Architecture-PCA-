"""Persistent evidence index. Only training-partition facts and passages enter it."""
import gzip
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

from data_pipeline.knowledge import split


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip().rstrip("?？").split())


def build(root):
    source = root/"knowledge"
    dest = root/"recovery/evidence.sqlite"
    dest.parent.mkdir(exist_ok=True)
    temp = dest.with_suffix(".tmp")
    db = sqlite3.connect(temp)
    try:
        db.executescript("""
            DROP TABLE IF EXISTS facts;
            DROP TABLE IF EXISTS passages;
            CREATE TABLE facts(query TEXT, answer TEXT, lang TEXT, origin TEXT);
            CREATE VIRTUAL TABLE passages USING fts5(text, origin UNINDEXED);
        """)
        with gzip.open(source/"mkqa.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if split(" ".join(row["query"].split())) != 0:
                    continue
                for lang, query in row["queries"].items():
                    values = [a["text"] for a in row["answers"][lang]
                              if a.get("text") and a["type"] not in ("unanswerable","long_answer")]
                    if values:
                        db.execute("INSERT INTO facts VALUES(?,?,?,?)",
                                   (normalize(query), ", ".join(dict.fromkeys(values)), lang,
                                    "MKQA/"+str(row["example_id"])))
        db.execute("CREATE INDEX by_query ON facts(query)")
        db.execute("CREATE INDEX by_origin ON facts(origin, lang)")
        for article in json.loads((source/"squad.json").read_text(encoding="utf8"))["data"]:
            if split(article["title"]) != 0:
                continue
            for i, para in enumerate(article["paragraphs"]):
                db.execute("INSERT INTO passages VALUES (?,?)",
                           (para["context"], f"SQuAD/{article['title']}/{i}"))
        db.commit()
        for table in ("facts", "passages"):
            print(table, db.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    finally:
        db.close()
    temp.replace(dest)


def retrieve(path, question, language=None):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        return lookup(db, question, language)
    finally:
        db.close()


def lookup(db, question, language=None):
    key = normalize(question)
    if not key:
        raise ValueError("Empty question")
    rows = db.execute("SELECT answer,lang,origin FROM facts WHERE query=?", (key,)).fetchall()
    if language and rows:
        rows = [r for _,_,source in rows for r in db.execute(
            "SELECT answer,lang,origin FROM facts WHERE origin=? AND lang=?", (source,language))]
    if rows and len({normalize(r[0]) for r in rows}) == 1:
        answer, lang, origin = rows[0]
        return dict(answer=answer, language=lang, source=origin, method="stored fact")
    stop = set("the what which how where are when why who was and does from with that for".split())
    terms = list(dict.fromkeys(w for w in re.findall(r"\w+", key) if len(w)>2 and w not in stop))
    if len(terms) >= 2:
        query = " AND ".join(f'"{w}"' for w in terms[:12])
        result = db.execute("SELECT text,origin FROM passages WHERE passages MATCH ? ORDER BY rank LIMIT 1",
                            (query,)).fetchone()
        if result:
            return dict(context=result[0],source=result[1],method="retrieved passage")
    return None


if __name__ == "__main__":
    build(Path("train/runs"))
