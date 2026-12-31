import sqlite3
import unittest

import torch

from model_core.discovery import ExploringFacts,program_answer
from model_core.native_paths import Plan
from model_core.native_votes import Votes
from model_core.program_induction import Compiler
from model_core.rediscovery import alternatives,merge
from model_core.retry_policy import Controller,recover,signals
from train.program_induction import withheld


def empty():
    return dict(anchors=["copper","valley","lighthouse"],cues=[],role="open",
                docs=[],spans=[],articles=0,intent=[])


class DiscoveryTests(unittest.TestCase):
    def test_held_out_subsequence(self):
        self.assertTrue(withheld(("director","birthPlace","country")))
        self.assertTrue(withheld(("creator","spouse","occupation")))
        self.assertFalse(withheld(("author","birthYear")))

    def test_rewrite_preserves_missing_term(self):
        trace = empty()
        trace["docs"] = [dict(context="Copper Valley")]
        result = alternatives("Copper Valley lighthouse",trace)
        self.assertIn(("copper","valley","lighthouse"),result["relax"])
        self.assertIn(("copper","valley"),result["relax"])

    def test_no_duplicate_votes_or_mutation(self):
        original,extra = empty(),empty()
        original["docs"] = [dict(context="same")]
        extra["docs"] = [dict(context="same"),dict(context="new")]
        extra["spans"] = [dict(document=0),dict(document=1)]
        out = merge(original,extra)
        self.assertEqual(out["spans"],[dict(document=1)])
        self.assertEqual(len(original["docs"]),1)
        self.assertEqual(len(merge(out,extra)["spans"]),1)

    def test_no_search_when_gap_score_low(self):
        net = Controller().eval()
        for param in net.parameters():
            param.data.zero_()
        net.head[-1].bias.data[0] = -8
        result = recover(empty(),Votes(),net,.5,.2,self.fail,
                         dict(title=True,relax=True,pivot=True))
        self.assertEqual(result["recovery"]["attempts"],[])

    def test_order_and_budget(self):
        net = Controller().eval()
        for param in net.parameters():
            param.data.zero_()
        net.head[-1].bias.data.copy_(torch.tensor([3.,2.,4.,1.]))
        calls = []
        def fetch(action):
            calls.append(action)
            return empty()
        recover(empty(),Votes(),net,.5,.2,fetch,dict(title=True,relax=True,pivot=True))
        self.assertEqual(calls,["relax","title"])

    def test_no_spans_have_no_implicit_support(self):
        trace = empty()
        x,missing = signals(trace,Votes())
        self.assertEqual(missing,trace["anchors"])
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x[5].item(),1.)

    def test_compiler_rejects_unknown_and_negative(self):
        model = Compiler({"of":2,"entity":3},["director"])
        self.assertIsNone(model.compile("Who is not the director of Echo?"))
        self.assertIsNone(model.compile("Owner of Echo"))
        self.assertIsNone(program_answer("Who is the current director of Echo?",None,None)["answer"])

    def test_missing_link_acquired_from_exact_title(self):
        class Archive:
            def entries(self,subject):
                return [("Ada","Ada (born 1 May 1970) is a writer."),
                        ("Ada (actor)","Ada (born 3 June 1980) is an actor.")]
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE facts(key,subject,kind,object,value,proof,url)")
        engine = ExploringFacts.__new__(ExploringFacts)
        engine.dates = engine.local = engine.objects = db
        engine.archive = Archive()
        result = engine.execute(Plan("Ada",("birthYear",)))
        self.assertEqual(result["answer"],"1970")
        self.assertEqual(result["steps"][0]["evidence"][0]["source"],"https://dbpedia.org/resource/Ada")
        db.executemany("INSERT INTO facts(key,subject,kind,object) VALUES ('ada','Ada','birthDate',?)",
                       [("1990-04-03",),("1980-02-01",)])
        self.assertEqual(engine.execute(Plan("Ada",("birthYear",)))["reason"],"competing claims")
