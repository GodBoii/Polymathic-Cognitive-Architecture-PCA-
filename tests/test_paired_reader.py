import sqlite3
import unittest

import torch

from model_core.evidence_loop import Comparison,distribution,group,pick
from model_core.path_search import Search
from model_core.second_read import candidates
from scripts.paired_reader import eligible,echoes_question
from train.self_label import propose
from train.temporal_detail import motion


class PairedTests(unittest.TestCase):
    def test_only_retry_reader_abstentions(self):
        for reason in ("multiple subjects or objects","conflicting statements",
                       "historical sources cannot verify current facts","multiple paths or endpoints"):
            self.assertFalse(eligible(dict(answer=None,decision=reason)))
        self.assertFalse(eligible(dict(answer="Alice",decision="no reliable winner")))
        self.assertTrue(eligible(dict(answer=None,decision="no reliable winner")))

    def test_review_excludes_structured_results(self):
        result = dict(method="predicate",answer="Ada",operations=["retrieve"])
        self.assertFalse(eligible(result,True))
        self.assertTrue(eligible(dict(result,method="library"),True))

    def test_multiword_echo(self):
        self.assertTrue(echoes_question("Who played 'Blue Moon'?","Blue Moon"))
        self.assertFalse(echoes_question("Who played 'Blue Moon'?","Moonlight"))
        self.assertFalse(echoes_question("Who played 'Blue Moon'?","Blue Light"))

    def test_exact_span_and_word_boundaries(self):
        doc = dict(context="Alice visited York.",title="York",source="x",coverage=1.)
        offsets = [(0,5),(1,5),(14,18),(14,17)]
        rows = candidates("Who visited York?",doc,offsets,[1,0,2,3],[1,0,2,3],[.8,.7,.2,.1])
        self.assertEqual([r["answer"] for r in rows],["Alice"])
        self.assertEqual(doc["context"][slice(*rows[0]["bounds"])],"Alice")

    def test_repeated_source_does_not_duplicate_support(self):
        def item(url,match):
            return dict(answer="Ada",features=[.4]+[0]*8+[match],source=url)
        rows,x = group([item("a",0),item("a",1),item("b",0)])
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(float(x[0,10]),.4)
        self.assertEqual(float(x[0,9]),1.)

    @torch.no_grad()
    def test_padding_and_null(self):
        net = Comparison().eval()
        x = torch.zeros(1,3,12)
        valid = torch.tensor([[True,False,False]])
        one = distribution(net,x[:,:1],valid[:,:1],2)
        full = distribution(net,x,valid,2)
        torch.testing.assert_close(one,full[:,:1])
        self.assertEqual(float(full[:,1:].sum()),0.)
        self.assertLess(float(full.sum()),1.)
        self.assertIsNone(pick([],net,2,.1))

    def test_unsupported_self_training(self):
        net = Comparison().eval()
        with torch.no_grad():
            net.score.weight.zero_()
            net.score.bias.fill_(8)
        x = torch.zeros(2,1,12)
        x[1,0,9] = 1
        accept,_ = propose(net,x,torch.ones(2,1,dtype=torch.bool))
        self.assertEqual(accept.tolist(),[False,True])

    def test_qualified_anchor_and_reverse_edge(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE edges(subject TEXT,kind TEXT,object TEXT)")
        db.executemany("INSERT INTO edges VALUES(?,?,?)",[
            ("Echo","type","Voice"),("Echo (film)","director","Alice"),
            ("Prize","winner","Alice")])
        paths = Search(db).paths("Which prize went to the director of Echo?")
        self.assertIn(("Echo (film)",("director","^winner")),paths)

    def test_motion_is_time_sensitive(self):
        frames = torch.ones(2,4,3,64,64)
        self.assertEqual(float(motion(frames).sum()),0.)
        frames[:,1] = 0
        self.assertGreater(float(motion(frames).sum()),0.)
