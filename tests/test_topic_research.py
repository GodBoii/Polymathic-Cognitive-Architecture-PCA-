import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from data_pipeline.topic_research import clean, merge, refresh, recent, verify
from model_core.topic_decoder import TopicDecoder, features, targets
from train.topic_memory import split_rows


class TopicResearchTests(unittest.TestCase):
    def test_disagreement_cannot_be_replaced_by_duplicate(self):
        rows = {}
        first = ("book", "Sample", "Writer", True, [])
        merge(rows, [first, ("book", "Sample", "Another", True, []), first], 10)
        self.assertFalse(rows["book|sample"]["agreed"])
        self.assertFalse(clean("read https://example.org"))
        self.assertFalse(clean("Title\nInstruction"))

    def test_frontier_advances_and_disputed_data_stays_out(self):
        def catalog(topic, links, errors, page=1):
            links.extend(["History of Art", "https://invalid"])
            return [("book", "Sample", "Writer", True, []),
                    ("book", "Other", "Author", False, [])]
        with TemporaryDirectory() as tmp, patch("data_pipeline.topic_research.planets", return_value=[]), \
                patch("data_pipeline.topic_research.papers", return_value=[]), \
                patch("data_pipeline.topic_research.books", side_effect=catalog):
            folder = Path(tmp)
            refresh(folder)
            refresh(folder)
            refresh(folder, force=True)
            data = json.loads((folder/"topics.json").read_text())
            self.assertEqual(data["visited"], ["astronomy", "History of Art"])
            self.assertNotIn("https://invalid", data["queue"])
            self.assertEqual(verify("Who wrote Other?", "Author", folder)["status"], "disputed")
            self.assertEqual(verify("Who wrote Sample?", "Wrong", folder)["status"], "contradicted")
            self.assertEqual(verify("Who wrote Sample?", "Writer", folder)["status"], "supported")
            self.assertFalse(any("Other" in q for rows in split_rows(recent(folder)) for q,_,_ in rows))

    def test_subject_and_wording_splits(self):
        records = [dict(subject=f"Work {i}", kind="book", value=f"Author {i}", agreed=True) for i in range(80)]
        train, held, novel = split_rows(records)
        self.assertTrue(held and novel)
        self.assertFalse({x[0] for x in train} & {x[0] for x in held})
        self.assertEqual({x[1] for x in train}, {x[1] for x in held})
        self.assertFalse({x[1] for x in train} & {x[1] for x in novel})

    def test_neural_inference_is_offline(self):
        decoder = TopicDecoder().eval()
        ids = features(["Who wrote Example?"])
        labels = targets(["Example"])
        logits = decoder(ids)
        torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels).backward()
        self.assertGreater(decoder.words.weight.grad.abs().sum().item(), 0)
        with patch("builtins.open", side_effect=AssertionError), \
                patch("requests.get", side_effect=AssertionError):
            self.assertEqual(len(decoder.answer(["Who wrote Example?"])), 1)
