import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_pipeline.art_stream import ArtStream
from data_pipeline.museum import publish
from data_pipeline.unified_pairs import decode


class DomainsTest(unittest.TestCase):
    def test_disjoint_sources_and_language_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for i, (domain, group) in enumerate([
                    ("books", "35"), ("books", "1342"), ("books", "1342"),
                    ("patents", "100000"), ("patents", "100000"), ("patents", "100001"),
                    *[("photos", None)] * 12]):
                pixels = np.full((64, 64, 3), i, dtype=np.uint8)
                items.append((pixels, dict(domain=domain, id=str(i), group=group,
                                           license="CC0" if domain == "photos" else "PD-US",
                                           caption=f"test {i}", prose="tag list" if not group else "actual prose")))
            publish(root / "a.npz", items)
            stream = ArtStream(root)
            stream.poll()
            self.assertEqual([decode(r[1]) for r in stream.val][:3], ["test 0", "test 3", "test 4"])
            self.assertEqual(len(stream.prose_indices), 1)
            batch = stream.batch(range(len(stream.train)), "cpu", rng=random.Random(5))
            for a, b in zip(batch[2], batch[3]):
                self.assertEqual((decode(a) + decode(b)).replace(" ", ""), "actualprose")
            restored = ArtStream(root, stream.history)
            self.assertEqual(stream.domains, restored.domains)
            self.assertEqual(stream.prose_indices, restored.prose_indices)

    def test_mislabeled_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish(root / "bad.npz", [(np.zeros((64, 64, 3), dtype=np.uint8),
                                       dict(id="x", domain="photos", license="PD-US"))])
            with self.assertRaisesRegex(ValueError, "license"):
                ArtStream(root).poll()
