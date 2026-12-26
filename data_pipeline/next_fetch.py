"""Download local research inputs with published integrity checks."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from data_pipeline.omni_fetch import fetch

GRID = "https://zenodo.org/api/records/3736465"
DOLLY = "databricks/databricks-dolly-15k"


def grid(row, root):
    path = root / row["key"]
    if path.name not in ("lombardgrid_audio.zip", "lombardgrid_alignment.zip", "lombardgrid_front.zip"):
        return
    temp = path.with_suffix(".download")
    if not path.exists():
        try:
            fetch(row["links"]["self"], temp)
        except requests.RequestException:
            fetch("https://zenodo.org/records/3736465/files/" + path.name + "?download=1", temp)
    source = path if path.exists() else temp
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if source.stat().st_size != row["size"] or "md5:" + digest != row["checksum"]:
        raise ValueError(f"Unexpected archive {path.name}")
    if source != path:
        temp.replace(path)
    print(path, path.stat().st_size, flush=True)


def download(root):
    root.mkdir(exist_ok=True, parents=True)
    response = requests.get(GRID, timeout=20)
    response.raise_for_status()
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(grid, row, root) for row in response.json()["files"]]
        fetch(f"https://huggingface.co/datasets/{DOLLY}/resolve/main/databricks-dolly-15k.jsonl",
              root / "instructions.jsonl")
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    download(parser.parse_args().root)
