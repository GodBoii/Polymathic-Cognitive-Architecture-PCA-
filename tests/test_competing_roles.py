import sqlite3
import unittest

import torch

from data_pipeline.typed_facts import statements
from model_core.clause_roles import contexts
from model_core.multitask import TransitionCorrection
from model_core.predicate import compose,lookup,resolve


class CompetingRoles(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE facts(key,subject,kind,object)")
        self.db.executemany("INSERT INTO facts VALUES (?,?,?,?)",[
            ("silver wave","Silver Wave","director","Ava Brook"),
            ("silver wave","Silver Wave","musicComposer","Max Ridge"),
            ("ava brook","Ava Brook","birthPlace","Paris"),
            ("ava brook","Ava Brook (poet)","birthPlace","Perth")])
        self.head = dict(labels=["director","musicComposer","unknown"],
                         vocab={"director":0,"directed":1,"composed":2},
                         weights=torch.tensor([[9.,9.,0.],[0.,0.,9.],[0.,0.,0.]]),
                         threshold=.7,bias=torch.zeros(3),
                         context="who is the director of entity directed composed music for".split())

    def test_role_switch_and_unknown(self):
        for question,answer in [("Who directed Silver Wave?","Ava Brook"),
                                ("Who composed the music for Silver Wave?","Max Ridge")]:
            result = lookup(self.db,question,self.head)
            self.assertEqual(result.render()["answer"],answer)
        for q in ("Who directed other Silver Wave?","Who never directed Silver Wave?",
                  "Who composed the music for Ava Brook?"):
            self.assertIsNone(lookup(self.db,q,self.head))

    def test_exact_intermediate_identity_and_conflict(self):
        q = "Where was the director of Silver Wave born?"
        answer = compose(self.db,q,self.head)
        self.assertEqual(answer.render()["answer"],"Paris")
        self.assertEqual(answer.steps,2)
        self.db.execute("INSERT INTO facts VALUES ('ava brook','Ava Brook','birthPlace','Rome')")
        self.assertIsNone(compose(self.db,q,self.head).bounds)

    def test_agreeing_variants_do_not_erase_disagreement(self):
        rows = [("Song","artist","Mira"),("Song (single)","musicalArtist","Mira")]
        self.assertEqual(resolve(rows,"artist").render()["answer"],"Mira")
        self.assertIsNone(resolve(rows+[("Song","artist","Jo")],"artist").bounds)
        self.assertIsNone(resolve(rows,"writer"))

    def test_clause_masks_name_and_rejects_negation(self):
        text = "It was composed by Sara Miles."
        span,context = next(contexts(text))
        self.assertEqual(text[slice(*span)],"Sara Miles")
        self.assertEqual(context,"it was composed by entity")
        self.assertFalse(list(contexts("It was not composed by Sara Miles.")))

    def test_filter_and_normalize_source(self):
        line = (b"<http://dbpedia.org/resource/Silver_Wave_(film)> <http://dbpedia.org/ontology/director> "
                b"<http://dbpedia.org/resource/Ava_Brook> .")
        self.assertEqual(list(statements([line,line.replace(b"director",b"misc"),b"junk"])),
                         [("silver wave","Silver Wave (film)","director","Ava Brook")])

    def test_transition_prefix_and_failure(self):
        model = TransitionCorrection(3)
        x = torch.ones(1,3)
        h = torch.tensor([[8,0,7,1]])
        self.assertTrue(model(x,h).eq(0).all())
        with torch.no_grad():
            model.pairs.weight[7].fill_(1.)
        torch.testing.assert_close(model(x,h)[:,:3],model(x,h[:,:3]))
        self.assertTrue(model(x,h)[0,2].eq(1.).all())
