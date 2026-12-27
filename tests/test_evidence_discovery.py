import sqlite3
import unittest

import torch

from data_pipeline.place_memory import acquire,candidate,fit,held
from model_core.fact_graph import FactGraph
from model_core.hypotheses import verify
from model_core.multitask import ActionContext,order_logits


class DiscoveryTests(unittest.TestCase):
    def test_causal_correction(self):
        layer = ActionContext(4)
        x = torch.eye(4)[:2]
        h = torch.tensor([[8,0,7],[8,2,1]])
        self.assertEqual(layer(x,h).abs().sum().item(),0)
        with torch.no_grad():
            for p in layer.parameters():
                p.normal_()
        torch.testing.assert_close(layer(x,h)[:,:1],layer(x,h[:,:1]))
        self.assertFalse(torch.equal(layer(x,h),layer(x.flip(0),h)))

    def test_ordinal_with_ties(self):
        x = torch.tensor([[0.,5.,1.]],requires_grad=True)
        y = torch.tensor([[0.,1.,5.]])
        self.assertGreater(order_logits(x,y).item(),0)
        torch.testing.assert_close(order_logits(x,y),-order_logits(y,x))
        self.assertEqual(order_logits(x,x).item(),0)
        order_logits(x,y).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_induction_excludes_held_subjects(self):
        rows = [(str(i),"test" if held(str(i)) else "train","X",True) for i in range(300)]
        self.assertEqual(fit(rows),["train"])
        for text in ("Port is not a city in Amber.","Port is a city in A.",
                     "Other is a city in Amber.","Port is a frog that lives in Amber."):
            self.assertIsNone(candidate("Port",text))

    def test_gap_and_conflict(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE docs(title,passage,url,lead)")
        db.execute("INSERT INTO docs VALUES ('Port','Port is a city in Amber.','b',1)")
        graph = FactGraph([("Mira","born_in","Port","Mira was born in Port","a")])
        graph.resolve = lambda subject: acquire(db,subject,["is a city in"])
        q = "Where is the birthplace of Mira located?"
        self.assertIsNone(graph.plan(q))
        db.execute("INSERT INTO docs VALUES ('Amber','Amber is a country.','c',1)")
        answer = graph.plan(q)
        self.assertEqual(answer.source,"a | b")
        self.assertEqual(answer.render()["answer"],"Amber")
        self.assertEqual(graph.plan("Is Port in Amber or Oslo?").render()["answer"],"Amber")
        graph.edges["port","capital_of"]["oslo"] = ("Oslo","Port is the capital of Oslo","d")
        self.assertIsNone(graph.plan("Is Port in Amber or Oslo?").bounds)

    def test_unverified_hypothesis(self):
        text = "Mira was not born in Oslo."
        doc = dict(context=text,title="Mira",source="a",rank=1.,coverage=1.)
        row = dict(answer="Oslo",doc=doc,bounds=(21,25),confidence=1.,peak=1.,allowed=True)
        weights = dict(coef=torch.zeros(40),bias=10.,threshold=.5)
        self.assertIsNone(verify("Where was Mira born?",[row],weights).bounds)
        self.assertIsNone(verify("Where was Mira born?",[],weights).bounds)
