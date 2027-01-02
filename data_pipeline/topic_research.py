"""Discover related topics using public catalog metadata and corroborate typed claims."""
import csv
import hashlib
import io
import json
import re
import time
from urllib.parse import quote, urlencode

from filelock import FileLock, Timeout

from data_pipeline.web_facts import ERRORS, ROOT, get

NASA = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urlencode(
    dict(query="select pl_name,hostname,disc_year from pscomppars", format="json"))
OEC = "https://raw.githubusercontent.com/OpenExoplanetCatalogue/oec_tables/master/comma_separated/open_exoplanet_catalogue.txt"
BOOKS = "https://gutendex.com/books/?"
LIBRARY = "https://openlibrary.org/search.json?"
INDEX = "https://api.openalex.org/works?"
REGISTRY = "https://api.crossref.org/works/"
SEEDS = ["astronomy", "architecture", "economics", "history", "literature", "mathematics"]
TEMPLATES = {
    "planet": ("In what year was {s} discovered?", "When was the exoplanet {s} discovered?",
               "Give the discovery year of {s}.", "What was the year of discovery for {s}?"),
    "book": ("Who wrote {s}?", "Who is the author of {s}?", "Name the writer of {s}.",
             "Which author wrote the book {s}?"),
    "paper": ("What year was {s} published?", "When was the paper {s} published?",
              "Give the publication year of {s}.", "In which year did the paper {s} appear?"),
}


def clean(text):
    if not isinstance(text, str) or not re.fullmatch(r"[\w .,'’():&-]{2,112}", text):
        return ""
    return " ".join(text.split())


def identity(text):
    return " ".join(text.casefold().split())


def year(value):
    return str(value) if re.fullmatch(r"(?:19|20)\d\d", str(value)) and int(value) <= time.gmtime().tm_year else ""


def read(url):
    raw = get(url)
    return raw, dict(url=url, sha256=hashlib.sha256(raw).hexdigest())


def planets():
    raw, left = read(NASA)
    other, right = read(OEC)
    catalog = {}
    for row in csv.DictReader(io.StringIO(other.decode("utf-8-sig"))):
        key = identity(row["name"])
        catalog.setdefault(key, set()).add(year(row["discoveryyear"]))
    for row in json.loads(raw):
        subject = clean(row["pl_name"])
        date = year(row["disc_year"])
        matches = catalog.get(identity(subject), set()) - {""}
        if subject and date and matches:
            yield "planet", subject, date, matches == {date}, [left, right]


def books(topic, links, errors, page=1):
    url = BOOKS + urlencode(dict(languages="en", topic=topic) if topic else dict(languages="en"))
    try:
        raw, left = read(url)
    except ERRORS as error:
        if not topic:
            raise
        errors.append("Book topic unavailable, trying popular titles: "+str(error)[:80])
        raw, left = read(BOOKS + urlencode(dict(languages="en", page=page)))
    checked = set()
    for row in json.loads(raw)["results"]:
        title = clean(row["title"])
        if not title or title in checked or len(row["authors"]) != 1 or row["media_type"] != "Text":
            continue
        parts = row["authors"][0]["name"].split(", ")
        if len(parts) != 2:
            continue
        author = clean(" ".join(reversed(parts)))
        if not author:
            continue
        checked.add(title)
        time.sleep(1.1)
        try:
            response, right = read(LIBRARY+urlencode(dict(title=title, limit=5, fields="author_name,title,key")))
            names = {identity(doc["author_name"][0]) for doc in json.loads(response)["docs"]
                     if identity(doc.get("title","")) == identity(title) and len(doc.get("author_name", [])) == 1}
            if names:
                yield "book", title, author, names == {identity(author)}, [dict(left, id=row["id"]), right]
            if identity(author) in names:
                links.extend(s.removeprefix("Category: ") for s in row["bookshelves"] if s.startswith("Category: "))
        except ERRORS as error:
            errors.append(str(error)[:120])
        if len(checked) >= 12:
            break


def papers(topic, links, errors):
    url = INDEX + urlencode(dict(search=topic, per_page=24, select="doi,title,publication_year,topics"))
    raw, left = read(url)
    count = 0
    for row in json.loads(raw)["results"]:
        title = clean(row["title"])
        date = year(row["publication_year"])
        doi = (row.get("doi") or "").removeprefix("https://doi.org/").lower()
        if not title or len(title)<12 or not date or not re.fullmatch(r"10\.\d{4,9}/[a-z0-9._();:/-]{2,100}", doi):
            continue
        count += 1
        try:
            response, right = read(REGISTRY+quote(doi, safe="/"))
            message = json.loads(response)["message"]
            if message["DOI"].lower() != doi or identity(message["title"][0]) != identity(title):
                continue
            confirmed = year(message["published"]["date-parts"][0][0])
            if confirmed:
                yield "paper", title, date, date == confirmed, [dict(left, doi=doi), right]
            if date == confirmed:
                links.extend(t["display_name"] for t in row["topics"])
        except ERRORS as error:
            errors.append(str(error)[:120])
        if count >= 10:
            break


def merge(records, claims, now):
    for kind, subject, value, agreed, sources in claims:
        key = kind+"|"+identity(subject)
        previous = records.get(key)
        if previous and (previous["value"] != value or not previous["agreed"]):
            agreed = False
        records[key] = dict(kind=kind, subject=subject, value=value, agreed=agreed,
                            sources=sources, checked=now)


def refresh(folder=ROOT, force=False):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/"topics.json"
    try:
        with FileLock(folder/"topics.lock", timeout=0):
            now = time.time()
            data = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
            if not force and now-data.get("last", 0) < 21600:
                return
            records = {k:v for k,v in data.get("records", {}).items() if now-v["checked"] < 30*86400}
            visited = data.get("visited", [])
            queue = data.get("queue") or SEEDS.copy()
            # Alternate broad seeds with related topics discovered in the catalogs.
            index = next((i for i,t in enumerate(queue) if t not in SEEDS), 0) if len(visited)%2 else 0
            topic = queue.pop(index)
            links, errors = [], []
            for name, stream in (("planet", planets()), ("book", books(topic if visited else "", links, errors, len(visited)+1)),
                                 ("paper", papers(topic, links, errors))):
                try:
                    merge(records, stream, now)
                except ERRORS as error:
                    errors.append(name+" "+str(error)[:120])
            visited.append(topic)
            for link in links:
                if re.fullmatch("[A-Za-z][A-Za-z -]{2,60}", link) and link not in queue+visited:
                    queue.append(link)
            result = dict(last=now, visited=visited[-100:], queue=queue[:100], records=records, errors=errors)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result), encoding="utf8")
            tmp.replace(path)
            print("research", topic, "frontier", len(queue), "records", len(records), "errors", errors[:4], flush=True)
    except Timeout:
        return


def recent(folder=ROOT):
    path = folder/"topics.json"
    if not path.exists():
        return []
    return [r for r in json.loads(path.read_text(encoding="utf8"))["records"].values()
            if 0 <= time.time()-r["checked"] < 30*86400]


def group(record):
    key = record["kind"]+"|"+record["subject"].casefold()
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10


def lessons(folder, sp):
    """Reserve the fourth form and exclude both evaluation buckets from training."""
    from data_pipeline.instruction_pairs import example
    parts = {i: [] for i in range(3)}
    for row in recent(folder):
        if not row["agreed"]:
            continue
        split = min(group(row), 2)
        for template in TEMPLATES[row["kind"]][:3]:
            q = template.format(s=row["subject"])
            item = example(sp, dict(instruction=q, context="", response=row["value"]), length=128)
            if item is not None and 0 not in item[0]:
                parts[split].append((q, "", row["value"]))
    return parts


def verify(question, answer, folder=ROOT):
    for row in recent(folder):
        forms = TEMPLATES[row["kind"]]
        if not any(identity(t.format(s=row["subject"])) == identity(question) for t in forms):
            continue
        if not row["agreed"]:
            return dict(status="disputed", sources=row["sources"])
        status = "supported" if identity(row["value"]) == identity(answer) else "contradicted"
        return dict(status=status, reference=row["value"], sources=row["sources"])
    return dict(status="unverified")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--next", action="store_true")
    refresh(force=parser.parse_args().next)
