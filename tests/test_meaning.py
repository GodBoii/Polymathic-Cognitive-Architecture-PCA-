import unittest

import torch

from data_pipeline.meaning_pairs import encode,contrast
from model_core.event_bridge import bind
from model_core.meaning_qa import select
from model_core.semantic_loop import Meaning,objective
from scripts.meaning_qa import check


class MeaningTests(unittest.TestCase):
    def setUp(self):
        self.model = Meaning().eval()

    def test_inference_reset_is_single_pass(self):
        x = torch.tensor([encode("Who arrived?", "Lara arrived after Eli.")])
        with torch.no_grad():
            one = self.model(x,rounds=1)
            independent = self.model(x,rounds=3,reset=True)
        for a,b in zip(one,independent):
            torch.testing.assert_close(a,b)

    def test_both_heads_and_recurrence_receive_gradients(self):
        x = torch.tensor([encode("Lara helped Eli.",s) for s in ("Eli helped Lara.","Lara helped Eli.")])
        rank,logits = self.model(x)
        loss = objective(rank,logits,torch.tensor([1,0]),torch.tensor([4,4]))
        loss.backward()
        for layer in (self.model.step.weight_hh,self.model.rank.weight,
                      self.model.classify[-1].weight,self.model.embed.weight):
            self.assertTrue(torch.isfinite(layer.grad).all())
            self.assertGreater(layer.grad.abs().sum().item(),0.)

    def test_rival_grouping(self):
        logits = torch.zeros(2,3)
        y = torch.tensor([0,1])
        rank = torch.tensor([-1.,2.])
        separate = objective(rank,logits,y,torch.tensor([1,2]))
        together = objective(rank,logits,y,torch.tensor([1,1]))
        self.assertGreater(together.item(),separate.item())

    def test_answer_window(self):
        ids,focus = encode("Where?", "Then "*125+"New York after lunch.", "New York")
        self.assertEqual(len(ids),96)
        self.assertEqual(sum(focus),2)
        self.assertEqual(sum(focus[:32]),0)
        with self.assertRaises(ValueError):
            encode("Where?","New York","Yorker")

    def test_reject_truncation_in_claim_mode(self):
        with self.assertRaises(ValueError):
            check(self.model,"X","long "*70,.5)
        with self.assertRaises(ValueError):
            encode("","passage")

    def test_unseen_contrast_names(self):
        train = next(contrast(False))[1][0][0]
        dev = next(contrast(True))[1][0][0]
        self.assertNotEqual(train.split()[0],dev.split()[0])

    def test_binding_preserves_relative_order_and_identity(self):
        a = bind("Pia joined in 1998.","Pia served from 1990 to 2000.")
        b = bind("Sam joined in 1820.","Sam served from 1800 to 1825.")
        self.assertEqual(a,b)
        self.assertNotEqual(a,bind("Sam joined in 1820.","Tam served from 1800 to 1825."))
        self.assertNotEqual(a,bind("Pia joined in 1998.","Pia served from 2000 to 2001."))

    def test_no_override_of_conflicts_or_bound_steps(self):
        for base in [dict(answer=None,reason="competing claims"),
                     dict(answer="Lara",steps=[{}],reason="unique recorded path")]:
            self.assertEqual(select(base,[],1.,0.,.5),base)

    def test_no_support_no_answer(self):
        base = dict(answer="Lara",reason="historical passage estimate")
        self.assertIsNone(select(base,[],.8,.05,.5)["answer"])
        pair = [dict(answer="Lara",score=.93,support=.8),dict(answer="Lee",score=.91,support=.6)]
        self.assertIsNone(select(dict(answer=None,reason="insufficient support"),pair,.8,.05,.5)["answer"])
