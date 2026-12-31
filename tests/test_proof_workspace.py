import unittest
from unittest.mock import patch

from model_core.corroboration import guard,witnesses

from data_pipeline.relation_windows import align
from model_core.claim_encoder import window
from model_core.proof_workspace import distinct,negative,clause,ProofWorkspace,score,graph_candidate
from model_core.query_synthesis import synthesize
from model_core.verified_discovery import adjudicate,decide,review_steps


class ProofTests(unittest.TestCase):
    def test_masked_mention(self):
        self.assertEqual(window("Written by Ada in 2001",11,14),window("Written by Grace in 2001",11,16))
        with self.assertRaises(ValueError):
            window("small",0,9)

    def test_no_ambiguous_training_role(self):
        self.assertEqual(list(align("Example","Example by Ada Gray.",[
            ("author","Ada Gray"),("director","Ada Gray")])),[])

    def test_clause_scope(self):
        text = "Echo was directed by Ada. Ada was never a producer."
        self.assertFalse(negative(clause(text,21,24)))
        self.assertTrue(negative(clause(text,26,29)))

    def test_duplicate_urls_and_copy(self):
        rows = [dict(source=s,clause=c,quality=x) for s,c,x in
                [("A","a",.9),("A","b",.8),("B","a",.7),("C","d",.5)]]
        self.assertEqual([v["source"] for v in distinct(rows)],["A","C"])

    def test_term_generation(self):
        q = "Where was Ada Gray born?"
        intent = dict(subject="ada gray",generated=["birthplace","ada","untrusted*","origin"])
        self.assertEqual(synthesize(q,{},intent),[["ada","gray","birthplace"],["ada","gray","origin"]])

    def test_competing_candidates(self):
        self.assertIsNone(adjudicate([{},{}],[.44,.43],.2)["answer"])

    def test_unaligned_echo_rejected(self):
        base = dict(answer="Ada")
        self.assertIsNone(decide(dict(base=base,typed=None,options=[],scores=[]),.5,.5)["answer"])

    def test_graph_disagreement_blocks(self):
        bundle = dict(base=dict(answer=None),typed=dict(answer="Paris",role_score=.9),
                      options=[dict(answer="London",evidence=[])],scores=[.8])
        self.assertIsNone(decide(bundle,.2,.6)["answer"])

    def test_broken_identity(self):
        steps = [dict(subject="A",relation="director",value="B",evidence=[dict(clause="A by B",source="u")]),
                 dict(subject="C",relation="birthYear",value="1988",evidence=[])]
        with patch("model_core.verified_discovery.score",return_value=[.99]):
            self.assertIsNone(review_steps(None,steps))

    def test_missing_value(self):
        step = dict(subject="A",relation="director",value="B",evidence=[dict(source="u",clause="A by C")])
        self.assertIsNone(review_steps(None,[step]))

    def test_copied_sources_and_related_snapshots(self):
        rows = [
            ("https://en.wikipedia.org/wiki/Echo", "Ada Gray was the author of Echo."),
            ("https://dbpedia.org/resource/Echo", "Echo was written by Ada Gray."),
            ("https://other.org/wiki/Echo", "Ada Gray was the author of Echo!"),
            ("https://other.org/wiki/Works", "The novel Echo is by Ada Gray.")]
        docs = [dict(title="Echo",source=url,context=text) for url,text in rows]
        support,negative = witnesses("Ada Gray",docs,["echo"],"echo")
        self.assertEqual(len(support),2)
        self.assertFalse(negative)

    def test_negation_and_unrelated_title(self):
        trace = dict(anchors=["echo"],docs=[
            dict(title="Echo",context="Echo was not written by Ada Gray.",source="https://one.org/a"),
            dict(title="Other",context="Ada Gray wrote another novel.",source="https://two.org/b")])
        result = guard(dict(answer="Ada Gray"),dict(answer=None),trace,dict(subject="echo"))
        self.assertIsNone(result["answer"])
        self.assertIn("opposition",result)

    def test_denial_applies_to_the_requested_role(self):
        docs = [dict(title="Echo",source="https://one.org/a",
                     context="Ada Gray has not stated the colour of Echo.")]
        self.assertEqual(witnesses("Ada Gray",docs,["echo"],"echo","author"),([],[]))
        docs[0]["context"] = "Ada Gray did not write Echo."
        self.assertEqual(len(witnesses("Ada Gray",docs,["echo"],"echo","author")[1]),1)

    def test_single_heading_is_not_corroboration(self):
        trace = dict(anchors=["echo"],docs=[
            dict(title="Echo",context="Books by Ada",source="https://one.org/a")])
        result = guard(dict(answer="Ada"),dict(answer="Ada"),trace,dict(subject="echo"))
        self.assertIsNone(result["answer"])

    def test_workspace_scores(self):
        from model_core.claim_encoder import FIELDS
        model = ProofWorkspace().eval()
        row = graph_candidate("Echo","director","Ada",[("Echo","Ada","Echo by Ada","u")],1,.9)
        values = score(model,[0.]*(len(FIELDS)+2),[row])
        self.assertTrue(0<=values[0]<=1)
        self.assertEqual(score(model,[],[]),[])
