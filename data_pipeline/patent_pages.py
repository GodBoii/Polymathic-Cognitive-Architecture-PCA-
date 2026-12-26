"""Cache historical US patent scans and accompanying text for local preparation."""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup


def cache(root, number):
    destination = root / f"{number}.json"
    if destination.exists():
        return
    source = f"https://patents.google.com/patent/US{number}A/en"
    page = requests.get(source, timeout=20)
    page.raise_for_status()
    soup = BeautifulSoup(page.content, "html.parser")
    pdf = soup.find("meta", attrs={"name": "citation_pdf_url"})
    if pdf is None or not re.fullmatch(
            rf"https://patentimages\.storage\.googleapis\.com/[a-f0-9/]+/US{number}\.pdf",
            pdf["content"]):
        return
    text = soup.select_one('section[itemprop="description"]')
    if text is None:
        return
    response = requests.get(pdf["content"], timeout=20)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        return
    title = soup.title.get_text().split(" - ", 1)[-1].split(" - Google")[0].strip()
    (root / f"{number}.pdf").write_bytes(response.content)
    destination.write_text(json.dumps(dict(url=source, title=title,
                                           prose=" ".join(text.stripped_strings)[:5000])), encoding="utf8")
    print(number, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    for n in range(100000, 100064):
        try:
            cache(args.root, n)
        except requests.RequestException as error:
            print(n, type(error).__name__, flush=True)
        time.sleep(0.3)
