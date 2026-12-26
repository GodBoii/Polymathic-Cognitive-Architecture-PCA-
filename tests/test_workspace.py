import unittest

import torch

from model_core.reader import features,batch
from model_core.reasoning import chain,conflict,supports_relation,Verdict
from train.calibrate_workspace import operating_point
from model_core.workspace import IntegratedPCA,decision
from train.workspace import loss


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,threads)
        torch.set_num_threads(2)
        torch.manual_seed(83)

    def test_pointer_fail_closed(self):
        self.assertIsNone(Verdict("reader","user","secret",None,1,"rejected").render()["answer"])
        with self.assertRaises(ValueError):
            Verdict("reader","user","short",(0,12),1,"invalid").render()

    def test_chain(self):
        question = "What is the outermost container of ring?"
        for end in ("cabinet","safe"):
            result = chain(question,f"Box is in {end}. Ring is inside Box.","user")
            self.assertEqual(result.render()["answer"],end)
            self.assertEqual(result.steps,2)
        for context in ("ring is in box. box is in ring.", "ring is in a. ring is in b.", "x is in y."):
            self.assertIsNone(chain(question,context,"user").render()["answer"])

    def test_conflict(self):
        text = "Ada was born in London in 1815. Ada was born in Berlin in 1816."
        self.assertTrue(conflict("Where was Ada born?",text))
        self.assertTrue(conflict("When was Ada born?",text))
        self.assertFalse(conflict("Where was Ada born?",text.replace("Berlin","London")))

    def test_relation_rejects_near_misses(self):
        for text,expected in [("Mira worked in Lima.",False),("Mira was not born in Lima.",False),
                              ("Mira was born in Lima.",True),("Samira was born in Lima.",False),
                              ("Mira was born in Oslo and worked in Lima.",False)]:
            start = text.index("Lima")
            self.assertEqual(supports_relation("Where was Mira born?",text,(start,start+4)),expected)

    def test_confidence_selection(self):
        pos = torch.tensor([True,True,True,False])
        hit = torch.tensor([True,True,False,False])
        scores = torch.tensor([.9,.85,.5,.6])
        threshold = operating_point(scores,hit,pos,minimum=2)
        self.assertEqual((scores>=threshold).tolist(),hit.tolist())
        with self.assertRaises(ValueError):
            operating_point(scores,hit,pos)

    def test_short_context_masks_and_gradients(self):
        model = IntegratedPCA(64,2).eval()
        rows = [features("Warsaw","Where?"),features("John is here in Sweden.","Where is John?")]
        x,q = batch(rows,"cpu")
        prompt = torch.tensor([[1,4,5,3],[1,9,8,6]])
        inputs,indices = model.inspect(x,q,prompt)
        self.assertEqual(int(inputs[1][0].sum()),1)
        history = model.workspace(*inputs)
        winners,scores = decision(history)
        self.assertEqual(indices[0,winners[0]].tolist(),[0,0])
        self.assertTrue(torch.isfinite(scores).all())
        target = torch.zeros_like(inputs[1])
        target[0,0] = True
        cost = loss(history,inputs[1],target,torch.tensor([True,False]))
        cost.backward()
        self.assertGreater(float(model.workspace.binding.weight.grad.norm()),0)
        self.assertGreater(float(model.workspace.refine.weight_ih.grad.norm()),0)
        self.assertGreater(float(model.core.pieces.weight.grad.norm()),0)
        with torch.no_grad():
            for parameter in model.workspace.parameters():
                parameter.zero_()
            model.workspace.related.bias.fill_(-20)
            self.assertEqual(len(model.workspace(*inputs,adaptive=True)),2)
            self.assertEqual(len(model.workspace(*inputs)),3)
        with self.assertRaises(ValueError):
            model.workspace(*inputs,rounds=0)

    def test_rejection_when_support_fails(self):
        for check,relation in [(-100.,100.),(100.,-100.)]:
            _,confidence = decision([(torch.tensor([[1.,0.]]),torch.tensor([[check,1.]]),
                                      torch.tensor([relation]))])
            self.assertLess(float(confidence),1e-5)
