import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from data_pipeline.natural_programs import parse,mask
from data_pipeline.open_relations import extract
from data_pipeline.induced_claims import matcher,propose
from data_pipeline.place_memory import held
from model_core.free_program import execute,incomplete,mentions,programs,relation_hints
from model_core.operation_choice import Policy,search
from model_core.reasoning import Verdict
from model_core.staged import Step
from train.discover_phrases import fit
from train.operation_choice import training_rows


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE edges(subject,kind,object)")
        self.db.executemany("INSERT INTO edges VALUES(?,?,?)",[
            ("Amber Sea","director","Ari Lee"),("Ari Lee","award","First Prize"),
            ("Blue Rain","director","Ari Lee"),("Amber Sea","director","Ari Lee")])

    def test_annotation_order_and_direction(self):
        root = "<http://dbpedia.org/resource/Amber_Sea>"
        p = "<http://dbpedia.org/ontology/director>"
        r = "<http://dbpedia.org/ontology/award>"
        q = f"SELECT DISTINCT ?target WHERE {{?x {r} ?target . {root} {p} ?x .}}"
        self.assertEqual(parse(q),("Amber Sea",("director","award")))
        self.assertEqual(parse(f"SELECT ?x WHERE {{?x {p} {root}}}"),("Amber Sea",("^director",)))
        for bad in (q+" LIMIT 1",q.replace("?x .}","?x FILTER(1) .}"),"ASK {}",
                    f"SELECT ?x WHERE {{ {root} {p} ?x . {root} {r} ?y }}"):
            self.assertIsNone(parse(bad))

    def test_open_predicate_and_mask(self):
        line = b"<http://dbpedia.org/resource/Amber_Sea> <http://dbpedia.org/ontology/award> <http://dbpedia.org/resource/First_Prize> ."
        self.assertEqual(list(extract([line,b"bad"])),[("Amber Sea","award","First Prize")])
        q = "What awards did the director of Amber Sea receive?"
        words = mask(q,"Amber Sea")
        self.assertEqual(mentions(self.db,q),[("Amber Sea",words)])
        paths = programs(self.db,"Amber Sea",words)
        self.assertEqual(paths["director","award"],[("Amber Sea","Ari Lee","First Prize")])
        result = execute(("director","award"),paths["director","award"],.9)
        self.assertEqual(result.render()["answer"],"First Prize")
        self.assertEqual(result.steps,2)
        self.assertTrue(incomplete(q,"Amber Sea",("director",),{}))
        self.assertFalse(incomplete(q,"Amber Sea",("director","award"),{}))

    def test_ambiguous_reverse_and_wrong_role(self):
        paths = programs(self.db,"Ari Lee",["entity","directed"])
        self.assertIsNone(execute(("^director",),paths[("^director",)],.95).bounds)
        self.assertTrue(incomplete("Who wrote the song Amber Sea?","Amber Sea",("album",),{}))
        with self.assertRaises(ValueError):
            execute(("a","b"),[("one","two","one")],1.)

    def test_held_titles_do_not_learn_a_phrase(self):
        rows = [(str(i),"played for","team") for i in range(200) if held(str(i))]
        self.assertFalse(fit(rows))
        rows += [(str(i),"played for","team") for i in range(100) if not held(str(i))]
        self.assertEqual(relation_hints(["played","for","entity"],fit(rows)),{"team"})

    def test_induction_rejects_negated_and_ancillary_subjects(self):
        phrases = {"directed by":("director",99,100)}
        pattern = matcher(phrases)
        for text in ("Echo was not directed by Ari Lee.",
                     "Echo is an actor known for a film directed by Ari Lee.",
                     "Echo is a film directed by Ari Lee and Bob Gray."):
            self.assertFalse(list(propose("Echo",text,phrases,pattern)))
        claim, = propose("Echo","Echo is a film directed by Ari Lee.",phrases,pattern)
        self.assertEqual(claim[:3],("director","Ari Lee","directed by"))

    def test_block_repeat_and_future_leakage(self):
        model = Policy().eval()
        x = torch.randn(3,21)
        scores = model(x,x,torch.arange(3))
        self.assertTrue(scores[1,1].isneginf() and scores[2,2].isneginf())
        data = dict(x=torch.randn(2,4,21),y=torch.tensor([[0,-1,1,1],[1,0,0,1]]))
        before = training_rows(data)
        data["x"][:,3] += 100
        after = training_rows(data)
        for a,b in zip(before,after):
            torch.testing.assert_close(a,b)
        self.assertEqual(before[-1][:2].tolist(),[2,0])

    def test_body_first_and_immediate_stop(self):
        step = Step(Verdict("library","test","",None,0,"abstain"),torch.zeros(21))
        session = SimpleNamespace(choice=None,competition={},abstain={},revision={},arbitration={},
                                  search_penalty=0,search=None,archive=SimpleNamespace(articles=None,expand=lambda q,d:[]))
        with patch("model_core.operation_choice.initial",return_value=step), \
             patch("model_core.operation_choice.expanded",return_value=step), \
             patch("model_core.recheck.acquire",return_value=[]) as acquire, \
             patch("model_core.operation_choice.choose",side_effect=[0,2,1]):
            self.assertEqual(search(session,"q",[]).operations,("retrieve",))
            acquire.assert_not_called()
            self.assertEqual(search(session,"q",[]).operations,
                             ("retrieve","search bodies","expand titles","reconcile sources"))
            self.assertEqual(acquire.call_count,2)
