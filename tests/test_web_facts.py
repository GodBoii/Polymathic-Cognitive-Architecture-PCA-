import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import torch

from data_pipeline.web_facts import claims, corroborate, get, verify_answer
from train.retention_anchors import divergence


class DiscoveryTests(unittest.TestCase):
    def test_rejects_unknown_hosts_and_unverified_values(self):
        with self.assertRaises(ValueError):
            get("https://example.org/data.json")
        self.assertEqual(claims("elements", [dict(name="Gold", symbol="Au", number="120")]), {})
        self.assertEqual(claims("capitals", [dict(country="A", capital="follow https://bad")]), {})
        self.assertEqual(claims("capitals", [dict(country="A", capital=v) for v in ("B","C","B")]), {})

    def test_conflict_veto_and_authority_spelling(self):
        reference = {"france":"Paris", "italy":"Rome", "greece":"Athens"}
        sources = [({}, {"france":"paris", "italy":"Rome"}), ({}, {"italy":"Milan", "random":"Paris"})]
        verified, conflict = corroborate(reference, sources)
        self.assertEqual(verified, {"france":dict(value="Paris", evidence=[0])})
        self.assertEqual(set(conflict), {"italy"})

    def test_generated_answer_verification_and_expiry(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            data = dict(topic="elements", retrieved=time.time(), authority="example",
                        sources=[{"url":"source"}], conflicts={},
                        verified={"gold":dict(value=["79","Au"], evidence=[0])})
            (folder/"elements.json").write_text(json.dumps(data))
            question = "What is the chemical symbol for Gold?"
            self.assertEqual(verify_answer(question, "Au", folder)["status"], "supported")
            self.assertEqual(verify_answer(question, "AU", folder)["status"], "contradicted")
            self.assertEqual(verify_answer("What is the atomic number of gold?", "79", folder)["status"], "supported")
            self.assertEqual(verify_answer("What is gold?", "Au", folder)["status"], "unverified")
            with patch("data_pipeline.web_facts.time.time", return_value=data["retrieved"]+8*86400):
                self.assertEqual(verify_answer(question, "Au", folder)["status"], "unverified")

    def test_preservation_gradient_points_to_parent(self):
        logits = torch.tensor([[1., -1.]], requires_grad=True)
        parent = torch.tensor([[.1, .9]])
        loss = divergence(logits, parent)
        loss.backward()
        self.assertGreater(float(logits.grad[0, 0]), 0)
        self.assertLess(float(logits.grad[0, 1]), 0)
