import unittest

import torch

from model_core.contrast import Contrast,adjust,describe
from model_core.reader import words


class ContrastTests(unittest.TestCase):
    def test_candidate_permutation(self):
        text = "Mira visited Berlin. Ada visited Rome."
        pairs = [[2,2],[6,6],[0,2]]
        q = "Which city did Ada visit?"
        ranker = Contrast().eval()
        inputs = torch.tensor(describe(text,q,pairs),dtype=torch.float32)
        reverse = torch.tensor(describe(text,q,pairs[::-1]),dtype=torch.float32)
        torch.testing.assert_close(ranker(inputs),ranker(reverse).flip(0))
        self.assertGreater(inputs[1,9],inputs[0,9])

    def test_query_change_changes_evidence(self):
        text = "Mira visited Berlin. Ada visited Rome."
        a,b = [describe(text,"Which city did "+subject+" visit?",[[2,2],[6,6]])
               for subject in ("Mira","Ada")]
        self.assertGreater(a[0][9],a[1][9])
        self.assertGreater(b[1][9],b[0][9])

    def test_empty_context_neighbors_and_padding(self):
        for text in ("One", "One.", "A. B?", "3.14", "東京。"):
            end = len(words(text))-1
            pairs = torch.tensor([[[0,end],[0,end+1]]])
            scores = torch.tensor([[1.,-10000.]])
            trace = [(scores,torch.zeros_like(scores),torch.ones(1))]
            output = adjust(trace,Contrast().eval(),.5,text,"What?",pairs)
            self.assertEqual(output[0][0].argmax().item(),0)
            self.assertTrue(torch.isfinite(output[0][0]).all())
            self.assertIs(output[0][1],trace[0][1])
