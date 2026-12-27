import sqlite3
import tempfile
import unittest
from pathlib import Path

import torch

from data_pipeline.recheck import build
from model_core.claim_review import passage
from model_core.diagnosis import Cause,Claim,diagnose,observations
from model_core.recheck import acquire,open_search
from model_core.reasoning import Verdict
from model_core.revision import revise


def head(preferred):
    # Force one prediction to check that no classifier can authorize a conflicting answer.
    labels = [cause.value for cause in Cause]
    return dict(labels=labels,hidden=torch.zeros(1,10),offset=torch.zeros(1),
                out=torch.zeros(len(labels),1),bias=torch.tensor([float(c==preferred) for c in Cause]))


def draft(text,value=None):
    start = text.index(value) if value else None
    bounds = None if start is None else (start,start+len(value))
    return Verdict("reader","user",text,bounds,1,"initial")


class ReviewTests(unittest.TestCase):
    def test_correct_role_and_span(self):
        text = "Echo was scored by Ada Liu. Echo was directed by Lee Doe (director)."
        result = passage(draft(text,"Ada Liu"),"Who directed Echo?",text,head(Cause.REASONING))
        out = result.render()
        self.assertEqual(out["initial_answer"],"Ada Liu")
        self.assertEqual(out["answer"],"Lee Doe (director)")
        self.assertEqual(out["diagnosis"],"incorrect reasoning")
        self.assertTrue(out["changed"])
        self.assertEqual(text[slice(*out["span"])],out["answer"])

    def test_recompute_chronology_with_conflicts_and_ties(self):
        q = "Who was born earlier, Ash or Dee?"
        text = "Ash was born in 1985. Dee was born in 1971."
        result = passage(draft(text,"Ash"),q,text,head(Cause.REASONING))
        self.assertEqual(result.render()["answer"],"Dee")
        self.assertEqual(result.diagnosis,"incorrect reasoning")
        for t,cause in [(text+" Dee was born in 1997.",Cause.CONFLICT),
                        (text.replace("1971","1985"),Cause.AMBIGUOUS),
                        ("Ash was born in 1985.",Cause.MISSING)]:
            result = passage(draft(t,"Ash"),q,t,head(Cause.SUPPORTED))
            self.assertIsNone(result.bounds)
            self.assertEqual(result.diagnosis,cause.value)

    def test_no_vote_overrides_contradiction(self):
        text = "Ada was born in 1940. Ada was born in 1940. Ada was born in 1941."
        result = passage(draft(text,"1940"),"What year was Ada born?",text,head(Cause.SUPPORTED))
        self.assertEqual(result.diagnosis,Cause.CONFLICT.value)
        self.assertIsNone(result.bounds)
        self.assertIn("1941",result.reason)

    def test_negation_and_role_absence(self):
        for text,expected in [
            ("Echo was produced by Ari Lee.",Cause.MISSING),
            ("Echo was not directed by Ari Lee.",Cause.MISSING),
            ("Echo was directed by Ari Lee. Echo was not directed by Ari Lee.",Cause.CONFLICT),
            ("Echo was directed by Ari Lee and Pat Wood.",Cause.AMBIGUOUS),
            ("Echo (film) was directed by Ari Lee. Echo (remake) was directed by Jay Li.",Cause.AMBIGUOUS)]:
            result = passage(draft(text,"Ari Lee"),"Who directed Echo?",text,head(Cause.SUPPORTED))
            self.assertEqual(result.diagnosis,expected.value)
            self.assertIsNone(result.bounds)

    def test_different_people_are_not_contradictory(self):
        claims = [Claim("J Smith I","birthDate","1901","A"),Claim("J Smith II","birthDate","1902","B")]
        self.assertEqual(diagnose(claims,"birthDate","1901",head(Cause.CONFLICT)),Cause.AMBIGUOUS)
        self.assertEqual(observations(claims,"birthDate","1901"),
                         observations(claims*2,"birthDate","1901"))

    def test_replacement_requires_new_support(self):
        old = draft("Alex","Alex")
        rows = [dict(doc=dict(source=name,context=name),answer=name,bounds=(0,len(name)))
                for name in ("Alex","Robin")]
        x = torch.zeros(2,12)
        x[1,0] = 10.
        score = dict(coef=torch.eye(12)[0],bias=0.,threshold=.3)
        self.assertEqual(revise(old,rows,x,score).render()["answer"],"Alex")
        x[0,2] = 1.
        self.assertEqual(revise(old,rows,x,score).render()["answer"],"Alex")
        x[1,2] = 1.
        self.assertEqual(revise(old,rows,x,score).render()["answer"],"Robin")

    def test_search_mentions_and_stale_index(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            db = sqlite3.connect(folder/"abstracts.sqlite")
            try:
                db.execute("CREATE TABLE entries(key,title,value)")
                db.execute("INSERT INTO entries VALUES ('alex','Alex','Alex directed Winter Light.')")
                db.commit()
                build(folder)
                search = open_search(folder)
                try:
                    q = "Who directed Winter Light?"
                    docs = acquire(search,db,q,[])
                    self.assertEqual([d["title"] for d in docs],["Alex"])
                    self.assertFalse(acquire(search,db,q,docs))
                    self.assertFalse(acquire(search,db,"Who?",[]))
                finally:
                    search.close()
                db.execute("UPDATE entries SET value='Other text'")
                db.commit()
                with self.assertRaises(ValueError):
                    open_search(folder)
            finally:
                db.close()
