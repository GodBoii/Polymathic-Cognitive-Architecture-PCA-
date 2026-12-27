import sqlite3
from types import SimpleNamespace
import unittest

import torch

from data_pipeline.identity import records
from model_core.abstention import decide
from model_core.acquisition import Archive,unique_alias
from model_core.entity_link import link,signature
from model_core.linked_dates import parse_birth,plan
from model_core.multitask import ActionDuration
from train.abstention import objective


class LinkedTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE entries(key,title,value)")
        self.db.execute("CREATE TABLE docs(title,passage,url,lead)")
        self.aliases = sqlite3.connect(":memory:")
        self.addCleanup(self.aliases.close)
        self.aliases.execute("CREATE TABLE entries(key,title,value)")
        self.aliases.execute("INSERT INTO entries VALUES ('mo lake','Mo Lake','Morgan Lake')")
        self.db.execute("INSERT INTO entries VALUES ('morgan lake','Morgan Lake','Morgan Lake (born July 5, 1971) writes plays.')")
        self.archive = Archive.__new__(Archive)
        self.archive.aliases = self.aliases
        self.archive.articles = self.db
        self.archive.linker = dict(coef=torch.zeros(25),bias=-8.,minimum=.8,margin=.2)
        self.session = SimpleNamespace(archive=self.archive,library=self.db,english=self.db)

    def test_missing_and_conflicting_identity(self):
        query = "What year was Mo Lake born?"
        answer = plan(self.session,query)
        self.assertEqual(answer.render()["answer"],"1971")
        self.assertEqual(answer.steps,2)
        self.db.execute("INSERT INTO docs VALUES ('Morgan Lake','Morgan Lake (born 5 July 1982) wrote books.','other',1)")
        self.assertIsNone(plan(self.session,query).bounds)
        self.assertIsNone(plan(self.session,"What year was Mo Lake XQZ born?").bounds)

    def test_alias_collision(self):
        self.assertEqual(unique_alias(self.aliases,"mo Lake"),"Morgan Lake")
        self.aliases.execute("INSERT INTO entries VALUES ('mo lake','Mo Lake','Morris Lake')")
        self.assertIsNone(unique_alias(self.aliases,"Mo Lake"))
        self.assertIsNone(plan(self.session,"When was Mo Lake born?").bounds)

    def test_date_and_title_masks(self):
        self.assertIsNone(parse_birth("Someone (born February 30, 2001)"))
        self.assertEqual(parse_birth("Author (2 March 1921 – 1 March 1990)")[0].year,1921)
        self.assertNotIn("lake",signature("lake","Lake is a novel.")[0])
        options = [("Lake (film)","a film"),("Lake (book)","a book")]
        same = dict(self.archive.linker,bias=9.)
        self.assertIsNone(link("lake","Lake is a book",options,same))

    def test_parsing_and_targeted_expansion(self):
        line = b'<http://dbpedia.org/resource/Mo_Lake> <http://dbpedia.org/ontology/wikiPageRedirects> <http://dbpedia.org/resource/Morgan_Lake> .'
        self.assertEqual(list(records([line],"aliases")),[("mo lake","Mo Lake","Morgan Lake")])
        result = self.archive.expand("Who is Mo Lake?",[])
        self.assertEqual(result[0]["title"],"Morgan Lake")
        self.assertTrue(result[0]["source"].endswith("/Morgan_Lake"))

    def test_no_evidence_and_ties(self):
        model = dict(coef=torch.ones(1),bias=0.,threshold=.3)
        item = dict(doc=dict(source="a",context="yes"),bounds=(0,3))
        self.assertIsNone(decide([],None,model).bounds)
        self.assertIsNone(decide([item],torch.tensor([[-9.]]),model).bounds)
        self.assertIsNone(decide([item,item],torch.tensor([[7.],[7.]]),model).bounds)
        self.assertEqual(decide([item],torch.tensor([[7.]]),model).render()["answer"],"yes")

    def test_removal_penalizes_a_plausible_but_incorrect_answer(self):
        scores = torch.tensor([[1.,2.,99.]],requires_grad=True)
        valid = torch.tensor([[True,True,False]])
        hits = torch.tensor([[True,False,False]])
        base = torch.autograd.grad(objective(scores,valid,hits,0.),scores)[0]
        with_removal = torch.autograd.grad(objective(scores,valid,hits),scores)[0]
        self.assertGreater(with_removal[0,1],base[0,1])
        self.assertEqual(with_removal[0,2],0.)

    def test_streak_causality(self):
        head = ActionDuration(2)
        x,h = torch.ones(1,2),torch.tensor([[8,1,1,1,2]])
        self.assertTrue(head(x,h).eq(0).all())
        with torch.no_grad():
            head.duration.weight[7].fill_(1.)
        torch.testing.assert_close(head(x,h)[:,:3],head(x,h[:,:3]))
        self.assertTrue(head(x,h)[0,2].eq(1.).all())
