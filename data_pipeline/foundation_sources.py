"""Pinned training shards. Keep source data and weights in ignored local storage."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import requests

from data_pipeline.omni_fetch import checksum, fetch

ARC = "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/"
SOURCES = {
    "math": ("openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet",
             "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"),
    "science": ("allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/train-00000-of-00001.parquet",
                "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167"),
    "easy": (ARC+"ARC-Easy/train-00000-of-00001.parquet",
             "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"),
    "challenge": (ARC+"ARC-Challenge/train-00000-of-00001.parquet",
                  "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"),
    "stories": ("roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/train-00000-of-00004-2d5a1467fff1081b.parquet",
                "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"),
    "docs": ("https://docs.python.org/3.15/archives/python-3.15-docs-text.zip",
             "e520b0ca8eb10c20955cc304b8116ebc89ec0abde2e7ebcc6caa3d34b36b4e49"),
    "education": ("HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/data/CC-MAIN-2013-20/train-00000-of-00014.parquet",
                  "fb989c566f6fba00ab61decc5f7aa1538a07d9b142e58a52ff790154528ffd03"),
}


def resume_shard(url, target, digest):
    """Keep verified-size range progress across network interruptions."""
    part = target.with_suffix(".parquet.part")
    for attempt in range(6):
        offset = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=90,
                              headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Server returned an unexpected offset")
                elif offset:
                    raise ValueError("Server did not resume the partial file")
                with part.open("ab") as output:
                    for block in r.iter_content(1024**2):
                        output.write(block)
            if checksum(part) != digest:
                raise ValueError(f"Invalid hash for {target}")
            part.replace(target)
            return target
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(5*(attempt+1))


def download(name):
    root = Path("train/runs/foundation")
    root.mkdir(exist_ok=True)
    path, digest = SOURCES[name]
    if name == "docs":
        output = fetch(path, root/"docs.zip", digest)
    elif name == "education" and not (root/"education.parquet").exists():
        output = resume_shard("https://huggingface.co/datasets/"+path, root/"education.parquet", digest)
    else:
        output = fetch("https://huggingface.co/datasets/"+path, root/f"{name}.parquet", digest)
    print(name, output.stat().st_size, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, SOURCES))
