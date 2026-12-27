"""Acquire typed edges from positive article statements. Preserve source and sentence."""
import json
from pathlib import Path
import re
import sqlite3

from model_core.library import open_index


PATTERNS = (
    ("born_in",r"was born in"),
    ("died_in",r"died in"),
    ("located_in",r"is (?:located |situated )?in"),
    ("capital_of",r"is the capital (?:city )?of"),
    ("founded_by",r"was founded by"),
    ("written_by",r"was written by"),
    ("directed_by",r"was directed by"),
)
NAME = r"[A-ZÀ-Þ][\w’'-]*(?: (?:[A-ZÀ-Þ][\w’'-]*|of|the|de|and)){0,6}"
EDGE = re.compile(rf"(?:^|(?<=[.!?]) )(?P<subject>{NAME}) (?P<verb>"+
                  "|".join(f"(?P<{name}>{pattern})" for name,pattern in PATTERNS)+
                  rf") (?:the )?(?P<object>{NAME})(?=[.,;]| in \d{{4}}|$)")


def extract(passage):
    for m in EDGE.finditer(passage):
        subject,obj = m["subject"],m["object"]
        if subject in {"It","He","She","They","This","The","His","Her"} or subject==obj:
            continue
        if any(s.endswith((" and"," of"," the")) or " and " in s for s in (subject,obj)):
            continue
        if obj in {"January","February","March","April","May","June","July","August",
                   "September","October","November","December"}:
            continue
        kind = next(key for key,_ in PATTERNS if m[key])
        yield subject,kind,obj,m[0].strip()


def acquire(root):
    source = open_index(root/"encyclopedia.sqlite")
    target = root/"relations.sqlite"
    tmp = target.with_suffix(".tmp")
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            DROP TABLE IF EXISTS edges;
            CREATE TABLE edges(subject TEXT COLLATE NOCASE,kind TEXT,object TEXT COLLATE NOCASE,
                               proof TEXT,url TEXT,UNIQUE(subject,kind,object,url));
        """)
        for title,text,url in source.execute("SELECT title,passage,url FROM docs"):
            for a,k,b,proof in extract(text):
                if a.casefold()!=title.casefold():
                    continue
                db.execute("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?)",(a,k,b,proof,url))
        db.execute("CREATE INDEX reverse ON edges(kind,object)")
        db.commit()
        print(json.dumps(dict(db.execute("SELECT kind,count(*) FROM edges GROUP BY kind"))))
    finally:
        source.close()
        db.close()
    tmp.replace(target)


if __name__=="__main__":
    acquire(Path("train/runs/library"))
