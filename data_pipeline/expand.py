"""Build local image/text shards. Publish in a staging directory before ingestion."""
import argparse
import hashlib
import io
import re
import textwrap
import zipfile
import json
from pathlib import Path

import fitz
import numpy as np
import pyarrow.parquet as pq
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFont, ImageOps

from data_pipeline.museum import publish

PHOTOS = "https://huggingface.co/datasets/KoalaAI/StockImages-CC0/resolve/main/data/train-00000-of-00002.parquet"
DIGEST = "8d0ab6f1c1da83682e752c00b96db0f9c00db9f3364622e776a65a54e49dad1a"
BOOKS = {10761: "Stevenson essays", 1342: "Pride and Prejudice", 1661: "Sherlock Holmes",
         76: "Huckleberry Finn", 35: "The Time Machine", 4300: "Ulysses"}


def fetch(path, url, digest=None):
    if not path.exists():
        temp = path.with_suffix(".partial")
        with requests.get(url, stream=True, timeout=120) as response, temp.open("wb") as f:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
        temp.replace(path)
    if digest:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected file digest: {path}")
    return path


def pair(image, domain, key, url, caption, prose, license, **extra):
    frame = ImageOps.pad(image.convert("RGB"), (64, 64), color="#808080")
    return np.array(frame), dict(id=f"{domain}-{key}", domain=domain, url=url, license=license,
                                 caption=caption, prose=prose, **extra)


def photos(root):
    file = pq.ParquetFile(fetch(root / "photos.parquet", PHOTOS, DIGEST))
    index = 0
    seen = set()
    for batch in file.iter_batches(16):
        for row in batch.to_pylist():
            index += 1
            tags = ", ".join(t.strip() for t in row["tags"].strip("' ").split(",") if t.strip())
            if len(tags) < 10 or tags in seen:
                continue
            seen.add(tags)
            with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
                yield pair(im, "photos", index, PHOTOS, "Photo: " + tags, tags, "CC0")


def astronomy(root):
    url = "https://www.gutenberg.org/cache/epub/25267/pg25267-h.zip"
    with zipfile.ZipFile(fetch(root / "25267.zip", url)) as archive:
        html = BeautifulSoup(archive.read("pg25267-images.html"), "html.parser")
        for tag in html.find_all("img"):
            filename = tag.get("src", "")
            if not filename.startswith("images/fig") or not tag.get("alt"):
                continue
            caption = re.sub(r"^Fig\.\s*\d+\.\s*—?", "", tag["alt"]).strip()
            paragraph = tag.find_next("p")
            if not caption or not paragraph:
                continue
            with Image.open(io.BytesIO(archive.read(filename))) as im:
                yield pair(im, "science", Path(filename).stem, url, caption,
                           paragraph.get_text(" ", strip=True), "PD-US")


def patents(root):
    for file in sorted((root / "patents").glob("*.json")):
        row = json.loads(file.read_text(encoding="utf8"))
        with fitz.open(file.with_suffix(".pdf")) as doc:
            for index in sorted({0, len(doc) - 1}):
                pix = doc[index].get_pixmap(matrix=fitz.Matrix(.5, .5), colorspace=fitz.csRGB)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                kind = "Patent drawing" if index == 0 else "Patent specification"
                yield pair(image, "patents", f"{file.stem}-{index}", row["url"],
                           f"{kind}: {row['title']}", row["prose"], "PD-US", group=file.stem)


def paragraphs(raw):
    parts = re.split(r"(?im)^\*{3}\s*(?:START|END) OF (?:THE|THIS) PROJECT GUTENBERG.*$", raw)
    if len(parts) != 3:
        raise ValueError("Unknown book boundaries")
    for para in re.split(r"\n\s*\n", parts[1]):
        text = " ".join(para.split())
        if 170 <= len(text) <= 1600 and "gutenberg" not in text.lower():
            yield text


def books(root):
    for number, title in BOOKS.items():
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        raw = fetch(root / f"{number}.txt", url).read_text(encoding="utf-8-sig")
        content = list(dict.fromkeys(paragraphs(raw)))
        for index in np.linspace(0, len(content) - 1, min(160, len(content)), dtype=int):
            text = content[index]
            page = Image.new("RGB", (440, 560), "white")
            draw = ImageDraw.Draw(page)
            draw.text((24, 20), title, fill="black", font=ImageFont.load_default(size=21))
            draw.multiline_text((24, 68), textwrap.fill(text, width=48), fill="black",
                                font=ImageFont.load_default(size=14), spacing=5)
            yield pair(page, "books", f"{number}-{index}", url, title + ": " + text,
                       text, "PD-US", group=str(number))


def build(root, out, domain):
    root.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    batch = []
    count = 0
    for item in dict(photos=photos, science=astronomy, books=books, patents=patents)[domain](root):
        batch.append(item)
        count += 1
        if len(batch) == 64:
            publish(out / f"{domain}-{count:05}.npz", batch)
            batch = []
    if batch:
        publish(out / f"{domain}-{count:05}.npz", batch)
    if not count:
        raise ValueError(f"No examples found for {domain}")
    print(domain, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("domains", nargs="+", choices=["books", "photos", "science", "patents"])
    args = p.parse_args()
    for domain in args.domains:
        build(args.root, args.out, domain)
