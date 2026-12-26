"""Cache research sources locally. Verify checksums where the host supplies them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import requests

VIDEO = "https://huggingface.co/datasets/dronefreak/Weizmann-Actions/resolve/599370ecdb63db3fe46ce55d3182ab4192766d52/data/train/"
SPEECH = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master"
COCO = "https://huggingface.co/datasets/detection-datasets/coco/resolve/main/"


def fetch(url, path, digest=None):
    for attempt in range(3):
        try:
            if not path.exists():
                tmp = path.with_suffix(path.suffix + ".part")
                with requests.get(url, stream=True, timeout=180) as response, tmp.open("wb") as f:
                    response.raise_for_status()
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
                if digest and checksum(tmp) != digest:
                    raise ValueError(f"Checksum failed for {path}")
                tmp.replace(path)
            elif digest and checksum(path) != digest:
                raise ValueError(f"Unexpected cached file {path}")
            return path
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 + attempt)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def video(root):
    rows = fetch(VIDEO + "metadata.jsonl", root / "video.jsonl").read_text().splitlines()
    def download(line):
        name = json.loads(line)["file_name"]
        if not re.fullmatch(r"[a-zA-Z0-9_]+\.mp4", name):
            raise ValueError(name)
        return fetch(VIDEO + name, root / name)
    with ThreadPoolExecutor(5) as pool:
        print("Video clips", len(list(pool.map(download, rows))), flush=True)


def coco(root, index):
    response = requests.get("https://huggingface.co/api/datasets/detection-datasets/coco/tree/main/data",
                            timeout=30)
    response.raise_for_status()
    row = next(r for r in response.json() if r["path"].startswith(f"data/train-{index:05d}-"))
    return fetch(COCO + row["path"], root / f"coco{index}.parquet", row["lfs"]["oid"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["video", "audio", "images"])
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.kind == "video":
        video(args.root)
    elif args.kind == "audio":
        fetch(SPEECH, args.root / "speech.zip", "63938a0ef8dee8870149d18fd455ff86e5edb1c7a783b87dd39f23a730cb6d53")
    else:
        coco(args.root, args.index)
