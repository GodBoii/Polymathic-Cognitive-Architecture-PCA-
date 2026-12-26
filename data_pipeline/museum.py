"""Publish immutable, bounded CC0 museum shards to a local training inbox."""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

API = "https://openaccess-api.clevelandart.org/api/artworks/"


def fetch(row):
    if row.get("share_license_status") != "CC0" or not row.get("title"):
        return None
    url = (row.get("images") or {}).get("web", {}).get("url", "")
    if not url.startswith("https://openaccess-cdn.clevelandart.org/"):
        return None
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as image:
            pixels = np.asarray(ImageOps.pad(image.convert("RGB"), (64, 64), color="#808080"))
    except (requests.RequestException, OSError) as exc:
        print("skipped", row["id"], str(exc), flush=True)
        return None
    caption = " ".join(str(row.get(k) or "") for k in ("type", "title", "technique"))
    meta = dict(id=str(row["id"]), url=url, license="CC0", caption=caption,
                prose=row.get("description") or row.get("tombstone") or caption)
    return pixels, meta


def publish(path, items):
    if not items:
        raise ValueError("No usable records")
    pixels, records = zip(*items)
    temp = path.with_suffix(".part")
    with temp.open("xb") as f:
        np.savez_compressed(f, images=np.stack(pixels), records=np.array([json.dumps(r) for r in records]))
    temp.rename(path)


def collect(root, pages, start):
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for page in range(start, start + pages):
            path = root / f"cma-{page:05d}.npz"
            if path.exists():
                continue
            for attempt in range(3):
                try:
                    response = requests.get(API, params=dict(cc0=1, has_image=1, limit=64, skip=64 * page),
                                            timeout=30)
                    response.raise_for_status()
                    rows = response.json()["data"]
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(3)
            if not rows:
                break
            items = [x for x in pool.map(fetch, rows) if x is not None]
            publish(path, items)
            print(path, len(items), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()
    collect(args.root, args.pages, args.start)
