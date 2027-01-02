"""Discover public structured datasets and corroborate individual claims."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import requests
from filelock import FileLock

REFERENCES = {
    "elements": "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV",
    "capitals": "https://api.worldbank.org/v2/country?format=json&per_page=400",
}
QUERIES = {
    "elements": ("periodic-table-json", "chemical elements json", "periodic table dataset"),
    "capitals": ("country-capitals", "world capitals json", "countries capitals dataset"),
}
HOSTS = {"api.github.com", "raw.githubusercontent.com", "pubchem.ncbi.nlm.nih.gov",
         "api.worldbank.org", "exoplanetarchive.ipac.caltech.edu", "api.openalex.org",
         "api.crossref.org", "gutendex.com", "openlibrary.org"}
ROOT = Path("train/runs/private/foundation/auto/web")
ERRORS = (requests.RequestException, ValueError, KeyError, IndexError, TypeError, RecursionError)


def get(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in HOSTS:
        raise ValueError("Unsupported origin")
    with requests.get(url, stream=True, timeout=(4, 10), allow_redirects=False,
                      headers={"User-Agent":"PCA-structured-research/1.0"}) as response:
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        data = bytearray()
        for block in response.iter_content(32768):
            if len(data)+len(block) > 2_000_000:
                raise ValueError("Response too large")
            data.extend(block)
    return bytes(data)


def name(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 64:
        return ""
    return value.strip() if all(c.isalpha() or c in " .-'" for c in value) else ""


def claims(topic, records):
    """Discard duplicates with conflicting values within a document."""
    if isinstance(records, dict):
        records = records.get(topic, records.get("countries", records.get("data", [])))
    if not isinstance(records, list) or len(records) > 2000:
        return {}
    values = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        if topic == "elements":
            subject = name(row.get("name"))
            number = str(row.get("number", row.get("atomicNumber", row.get("atomic_number"))))
            symbol = str(row.get("symbol"))
            if not re.fullmatch("[1-9][0-9]{0,2}", number) or int(number)>118 or not re.fullmatch("[A-Z][a-z]?", symbol):
                continue
            value = [number, symbol]
        else:
            subject = name(row.get("country") or row.get("name"))
            capital = row.get("capital") or row.get("capitalCity")
            if isinstance(capital, list) and len(capital)==1:
                capital = capital[0]
            value = name(capital)
        if subject and value:
            k = subject.casefold()
            values[k] = value if values.get(k, value) == value else None
    return {k:v for k,v in values.items() if v}


def authority(topic, data):
    if topic == "elements":
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        records = [dict(name=r["Name"], number=r["AtomicNumber"], symbol=r["Symbol"]) for r in rows]
    else:
        records = [r for r in json.loads(data)[1] if r["region"]["id"] != "NA"]
    result = claims(topic, records)
    if len(result) < 100:
        raise ValueError("Incomplete authority file")
    return result


def discover(topic, turn, errors):
    query = QUERIES[topic][turn % len(QUERIES[topic])]
    search = "https://api.github.com/search/repositories?q="+requests.utils.quote(query)+"&per_page=10"
    items = json.loads(get(search))["items"]
    found = []
    for repo in items[:7]:
        try:
            slug, branch = repo["full_name"], repo["default_branch"]
            if repo.get("fork") or not re.fullmatch(r"[\w.-]+/[\w.-]+", slug) or not re.fullmatch(r"[\w.-]+", branch):
                continue
            tree = json.loads(get(f"https://api.github.com/repos/{slug}/git/trees/{branch}?recursive=1"))
            files = [r for r in tree["tree"] if r["type"]=="blob" and 1200 < r.get("size",0) < 1500000
                     and re.fullmatch(r"[\w./-]+\.json", r["path"]) and ".." not in r["path"]]
            files.sort(key=lambda f: ("capital" not in f["path"].lower(), len(f["path"])))
            for file in files[:2]:
                url = f"https://raw.githubusercontent.com/{slug}/{branch}/"+file["path"]
                raw = get(url)
                rows = claims(topic, json.loads(raw))
                if len(rows) >= 25:
                    found.append((dict(url=url, owner=slug.split("/")[0], blob=file["sha"],
                                       sha256=hashlib.sha256(raw).hexdigest()), rows))
                    break
        except ERRORS as error:
            errors.append(str(error)[:100])
        if len(found) >= 3:
            break
    return query, found


def corroborate(reference, sources):
    verified, conflicts = {}, {}
    for key, expected in reference.items():
        evidence = [(i, rows[key]) for i, (_,rows) in enumerate(sources) if key in rows]
        def canonical(value):
            return value.casefold() if isinstance(value, str) else value
        if any(canonical(answer) != canonical(expected) for _,answer in evidence):
            conflicts[key] = evidence
        elif evidence:
            # Only the authority's canonical fields may enter training.
            verified[key] = dict(value=expected, evidence=[i for i,_ in evidence])
    return verified, conflicts


def refresh(folder=ROOT, now=None, force=False):
    folder.mkdir(exist_ok=True, parents=True)
    with FileLock(folder/"discovery.lock", timeout=0):
        stamp = folder/"last.json"
        last = json.loads(stamp.read_text()) if stamp.exists() else dict(time=0, turn=0)
        now = time.time() if now is None else now
        if not force and now-last["time"] < 21600:
            return
        for topic, url in REFERENCES.items():
            errors = []
            try:
                raw = get(url)
                reference = authority(topic, raw)
                target = folder/f"{topic}.json"
                query, sources = discover(topic, last["turn"] if target.exists() else 0, errors)
                verified, conflicts = corroborate(reference, sources)
                if len(verified) < 25:
                    raise ValueError("Insufficient corroborated facts")
                result = dict(topic=topic, query=query, retrieved=now, authority=url,
                              authority_sha256=hashlib.sha256(raw).hexdigest(),
                              sources=[meta for meta,_ in sources], verified=verified,
                              conflicts=conflicts, errors=errors)
                tmp = folder/f"{topic}.tmp"
                tmp.write_text(json.dumps(result, ensure_ascii=True), encoding="utf8")
                tmp.replace(folder/f"{topic}.json")
                print(topic, len(sources), "sources", len(verified), "corroborated", len(conflicts), "conflicts", flush=True)
            except ERRORS as error:
                print(topic, "discovery unavailable", str(error)[:100], errors[:3], flush=True)
        tmp = stamp.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(time=now, turn=last["turn"]+1)))
        tmp.replace(stamp)


def latest(folder=ROOT):
    for topic in REFERENCES:
        path = folder/f"{topic}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf8"))
            if 0 <= time.time()-data["retrieved"] < 7*86400:
                yield data


def verify_answer(question, answer, folder=ROOT):
    patterns = (
        ("capital", r"(?:what is the capital(?: city)? of|which city serves as the capital of|name the capital of) (.+?)"),
        ("number", r"(?:what is the atomic number of|give the atomic number of) (.+?)"),
        ("number", r"what atomic number does (.+?) have"),
        ("symbol", r"(?:what is the|give the) chemical symbol for (.+?)"),
    )
    for field, pattern in patterns:
        hit = re.fullmatch(pattern+r"[?.]?", " ".join(question.split()), re.IGNORECASE)
        if hit:
            return check(hit[1], field, answer, folder)
    from data_pipeline.topic_research import verify
    return verify(question, answer, folder)


def check(subject, field, answer, folder=ROOT):
    topic = "capitals" if field == "capital" else "elements"
    key = subject.strip().casefold()
    for data in latest(folder):
        if data["topic"] != topic:
            continue
        if key in data["conflicts"]:
            return dict(status="disputed", authority=data["authority"],
                        sources=[data["sources"][i]["url"] for i,_ in data["conflicts"][key]])
        row = data["verified"].get(key)
        if row:
            value = row["value"] if field == "capital" else row["value"][{"number":0,"symbol":1}[field]]
            equal = value == answer.strip() if field == "symbol" else value.casefold() == answer.strip().casefold()
            return dict(status="supported" if equal else "contradicted", reference=value,
                        authority=data["authority"], retrieved=data["retrieved"],
                        sources=[data["sources"][i]["url"] for i in row["evidence"]])
    return dict(status="unverified")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--check", nargs=3, metavar=("SUBJECT","FIELD","ANSWER"))
    args = parser.parse_args()
    if args.refresh or not args.check:
        refresh(force=args.refresh)
    if args.check:
        if args.check[1] not in ("capital", "number", "symbol"):
            parser.error("Use capital, number or symbol")
        print(json.dumps(check(*args.check), indent=2))
