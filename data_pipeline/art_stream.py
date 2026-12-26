"""Append-only corpus with deterministic held-out images and content-checked resume."""
import hashlib
import json

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.unified_pairs import tokens


class ArtStream:
    def __init__(self, root, history=None, enrich=False):
        self.enrich = enrich
        self.by_domain = {}
        self.records = {}
        self.details = {}
        self.root = root
        self.history = {}
        self.seen = set()
        self.objects = set()
        self.train = []
        self.val = []
        self.domains = {}
        self.prose_indices = []
        self.prose_seen = set()
        for name, digest in (history or {}).items():
            if name != (root / name).name:
                raise ValueError("Invalid shard name")
            self.add(root / name, digest)

    def add(self, path, expected=None):
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and checksum != expected:
            raise ValueError(f"Changed training shard: {path.name}")
        with np.load(path, allow_pickle=False) as shard:
            images, rows = shard["images"], shard["records"]
        if images.dtype != np.uint8 or images.shape != (len(rows), 64, 64, 3) or not 1 <= len(rows) <= 64:
            raise ValueError(f"Invalid image batch: {path}")
        staged = []
        for pixels, raw in zip(images, rows):
            item = json.loads(str(raw))
            domain = item.get("domain", "art")
            required = {"art": "CC0", "photos": "CC0", "books": "PD-US",
                        "science": "PD-US", "patents": "PD-US"}
            if domain not in required or item["license"] != required[domain] or not str(item["id"]).strip():
                raise ValueError("Invalid domain, source license or ID")
            group = item.get("group")
            if domain in ("books", "patents") and not group:
                raise ValueError("Missing source group")
            caption = " ".join(item["caption"].split()).encode()[:94].decode(errors="ignore")
            prose = " ".join(item["prose"].split())
            if len(prose) < 4:
                continue
            key = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "big") >> 1
            held = key % 10 == 0
            if domain == "books":
                held = group == "35"
            elif domain == "patents":
                held = int(group) % 8 == 0
            staged.append((item, key, torch.from_numpy(pixels.copy()), tokens(caption), prose, domain, held))
        for item, key, image, caption, prose, domain, held in staged:
            obj = str(item["id"])
            if key in self.seen or obj in self.objects:
                continue
            self.seen.add(key)
            self.objects.add(obj)
            self.domains[key] = domain
            target = self.val if held else self.train
            if self.enrich:
                from data_pipeline.grounding import describe, detail_text
                record = describe(image.numpy(), item)
                self.records[key] = record
                self.details[key] = tokens(detail_text(record), limit=226)
                if not held:
                    self.by_domain.setdefault(domain, []).append(len(target))
            if not held and domain != "photos" and prose not in self.prose_seen:
                self.prose_indices.append(len(target))
                self.prose_seen.add(prose)
            target.append((image, caption, prose, key))
        self.history[path.name] = checksum

    def poll(self):
        count = len(self.history)
        for path in sorted(self.root.glob("*.npz")):
            if path.name not in self.history:
                self.add(path)
        return len(self.history) - count

    def batch(self, indices, device, validation=False, rng=None):
        source = self.val if validation else self.train
        images, captions, prose, keys = zip(*(source[i] for i in indices))
        # Draw language tasks independently of image captions. Repeated catalogue
        # entries receive one vote, and tag lists never become language targets.
        if not validation and self.prose_indices and "books" in self.domains.values():
            prose = [source[i][2] for i in rng.choices(self.prose_indices, k=len(images))]
        before, after = [], []
        for string in prose:
            cut = len(string) // 2 if validation else rng.randrange(1, len(string))
            left = string[:cut].rstrip().encode()[-94:].decode(errors="ignore")
            right = string[cut:].lstrip().encode()[:94].decode(errors="ignore")
            before.append(tokens(left))
            after.append(tokens(right))

        def pad(rows):
            return pad_sequence(rows, batch_first=True, padding_value=3).to(device)

        image = torch.stack(images).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1
        return image, pad(captions), pad(before), pad(after), torch.tensor(keys, device=device)
