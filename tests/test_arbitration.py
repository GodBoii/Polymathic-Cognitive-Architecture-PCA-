import unittest

import torch

from model_core.arbitration import article_id,arbitrate,corroboration,select
from model_core.reasoning import Verdict
from model_core.revision import EXTRA_SUPPORT


def item(name,url,text):
    pos = text.index(name)
    return dict(doc=dict(context=text,source=url),answer=name,bounds=(pos,pos+len(name)),allowed=True)


class ArbitrationTests(unittest.TestCase):
    def setUp(self):
        self.first = Verdict("library","old","Ada",(0,3),1,"initial",.4)
        self.rows = [item("Ada","old","Ada"),item("Eve","new","Eve")]
        self.head = dict(coef=torch.tensor([1.]),bias=0.,accept=.25,keep=.05,margin=.15)
        self.old = torch.tensor([True,False])

    def choose(self,scores,support=(0.,1.)):
        x = torch.zeros(2,12)
        x[:,EXTRA_SUPPORT] = torch.tensor(support)
        return select(self.first,self.rows,x,torch.tensor(scores).float()[:,None],self.old,self.head)

    def test_duplicate_wikipedia_sources_are_not_votes(self):
        a = "https://en.wikipedia.org/wiki/Moon_Lake"
        b = "https://dbpedia.org/resource/Moon%20Lake"
        self.assertEqual(article_id(a),article_id(b))
        first = item("Ada",a,"Ada directed Moon Lake.")
        other = item("Ada",b,"Moon Lake was directed by Ada.")
        mirrored = item("Ada","https://host/copy",first["doc"]["context"])
        votes = corroboration("Who directed Moon Lake?",[first],[first,other,mirrored])
        self.assertEqual(votes[0,2],0.)

    def test_new_article_must_mention_complete_answer(self):
        question = "Who directed Echo?"
        first = item("Ada","old","Ada directed Echo.")
        miss = item("Adam","new","Adam directed Echo.")
        self.assertEqual(corroboration(question,[first],[first,miss])[0,2],0.)
        hit = item("Ada","new","Echo was directed by Ada.")
        self.assertEqual(corroboration(question,[first],[first,hit])[0,3],1.)

    def test_close_alternative_keeps_original(self):
        result = self.choose([2.,2.1])
        self.assertFalse(result.render()["changed"])
        self.assertEqual(result.source,"old")

    def test_overturn_requires_direct_second_pass_support(self):
        self.assertEqual(self.choose([1.,10.],(1.,0.)).render()["answer"],"Ada")
        out = self.choose([1.,10.])
        self.assertEqual(out.render()["answer"],"Eve")
        self.assertEqual(out.render()["initial_answer"],"Ada")
        self.assertEqual(out.source,"new")

    def test_abstain_and_empty_evidence(self):
        self.assertIsNone(self.choose([-10.,-10.]).bounds)
        result = arbitrate("Why?",self.first,[],None,[],{},self.head)
        self.assertFalse(result.render()["changed"])

    def test_wrong_source_span_is_rejected(self):
        self.rows[1]["bounds"] = (0,1)
        with self.assertRaises(ValueError):
            self.choose([1.,10.])
