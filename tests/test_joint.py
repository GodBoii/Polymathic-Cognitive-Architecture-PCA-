import unittest

import torch

from model_core.grounded_media import MediaMatch
from model_core.joint import JointPCA
from model_core.order import compare
from model_core.reader import batch,features,words
from model_core.reference import Reference
from train.joint import marginal,matches,objective,shortlist


class JointTests(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)
        torch.manual_seed(21)

    def test_marginal_rewards_every_valid_occurrence(self):
        text = "Red fox. Red fox."
        self.assertEqual(list(matches(text,"Red fox",words(text))),[1,97])
        logits = torch.tensor([[1.,2.,3.],[1.,2.,3.]],requires_grad=True)
        y = torch.tensor([[True,False,True],[False,False,False]])
        cost = marginal(logits,y)
        cost.backward()
        self.assertTrue((logits.grad[0,y[0]]<0).all())
        self.assertTrue((logits.grad[1]==0).all())
        self.assertAlmostEqual(cost.item(),-float(logits[0].detach().softmax(0)[y[0]].sum().log()),places=5)

    def test_missing_gold_still_trains_encoder(self):
        model = JointPCA(64,2).eval()
        rows = [features(" ".join(["word"]*22),"Which word?"),features("one","Why?")]
        x,q = batch(rows,"cpu")
        prompt = torch.tensor([[1,5,6,2],[1,8,9,2]])
        outputs = model.analyze(x,q,prompt)
        trace,pairs,dense,valid = outputs
        self.assertEqual(int(valid[1].sum()),1)
        self.assertTrue((dense[1,1:] < -1000).all())
        y = torch.zeros_like(dense.flatten(1),dtype=torch.bool)
        taken = {32*a+b-a for a,b in pairs[0].tolist()}
        y[0,next(k for k in range(22) if k not in taken)] = True
        self.assertFalse(shortlist(y,pairs,valid).any())
        cost = objective(outputs,y,torch.tensor([True,False]))
        cost.backward()
        for p in [model.energy.length.weight,model.reader.passage.weight_ih_l0,
                  model.core.pieces.weight,model.recall.embed.weight,model.workspace.binding.weight]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.norm()),0)
        self.assertEqual(len(trace),3)

    def test_order_requires_consistent_path(self):
        text = "Bo is younger than Ada. Bo is older than Cal. Cal is taller than Ada."
        q = "Who is older, Ada or Cal?"
        result = compare(q,text,"example")
        self.assertEqual(result.render()["answer"],"Ada")
        self.assertEqual(result.steps,2)
        self.assertEqual(compare("Who is younger, Ada or Cal?",text,"example").render()["answer"],"Cal")
        for bad in (text+" Cal is older than Ada.", "Ada is taller than Cal.","Ada is not older than Cal."):
            self.assertIsNone(compare(q,bad,"example").render()["answer"])

    def test_source_lookup_and_arithmetic(self):
        graph = Reference(dict(places={"AAA":dict(name="Amber",official="Amber",capital=["A"],area=2),
                                       "BBB":dict(name="Blue",official="Blue",capital=["B"],area=3)},
                               atoms={1:dict(name="Hydrogen",symbol="H"),2:dict(name="Helium",symbol="He")}))
        self.assertEqual(graph.plan("Which is larger, Amber or Blue?").render()["answer"],"Blue")
        self.assertEqual(graph.plan("What element has 1 more proton than Hydrogen?").render()["answer"],"Helium")
        self.assertIsNone(graph.plan("What element has 9 more protons than H?").render()["answer"])
        self.assertIsNone(graph.plan("What is the meaning of life?"))

    def test_text_prototypes_permute_with_labels(self):
        model = MediaMatch(16)
        x = torch.rand(4,16)
        q = torch.rand(5,128)
        for kind in ("speech","image","video"):
            torch.testing.assert_close(model(kind,x,q).flip(1),model(kind,x,q.flip(0)))
