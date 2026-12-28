import unittest
from types import SimpleNamespace

import torch
from torch import nn

from model_core.diagnosis import Cause,reviewed
from model_core.dual_path import compare_births
from model_core.loop_query import LoopResult
from model_core.operation_loop import OperationLoop
from model_core.program_stages import program_ids
from model_core.reasoning import Verdict
from model_core.staged import control,Step
from train.operation_loop import targets


class SharedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self,x,key_padding_mask=None):
        self.calls += 1
        return x+x.mean(1,keepdim=True)


class StagedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)
        self.blocks = [SharedBlock() for _ in range(4)]
        self.policy = OperationLoop(16).eval()
        self.calls = []

    def observe(self,index):
        self.calls.append(index)
        answer = ("early","draft","verified")[index]
        verdict = Verdict("library","source",answer,(0,len(answer)),1,"check")
        if index==2:
            verdict = reviewed(verdict,verdict,Cause.SUPPORTED,"confirmed")
        return Step(verdict,torch.zeros(21)),index+1

    def test_early_exit_prevents_future_retrieval(self):
        result = control(self.policy,self.blocks,(100.,100.,0.),self.observe)
        self.assertEqual(self.calls,[0])
        self.assertEqual(result.render()["answer"],"early")
        self.assertEqual(result.passages,1)
        self.assertEqual([b.calls for b in self.blocks],[0,1,1,0])

    def test_force_and_reject_revision(self):
        result = control(self.policy,self.blocks,(100.,100.,-100.),self.observe,True)
        self.assertEqual(self.calls,[0,1,2])
        self.assertEqual(result.render()["answer"],"verified")
        self.assertEqual(result.render()["diagnosis"],"supported")
        self.assertEqual(result.passages,6)
        self.assertEqual(len(result.operations),4)
        result = control(self.policy,self.blocks,(-100.,-100.,-100.),self.observe)
        self.assertEqual(result.render()["answer"],"draft")

    def test_prefix_invariance_and_distinct_adapters(self):
        x = torch.randn(3,3,21)
        first = self.policy(self.blocks,x)
        x[:,2] += 5
        second = self.policy(self.blocks,x)
        torch.testing.assert_close(first[:,:2],second[:,:2])
        self.assertFalse(torch.allclose(first[:,2:],second[:,2:]))
        second.sum().backward()
        for adapter in self.policy.adapters:
            self.assertGreater(adapter[1].weight.grad.abs().sum().item(),0.)
        with self.assertRaises(ValueError):
            self.policy.step(self.blocks,2,x[:,0])

    def test_gain_and_regression_targets(self):
        y = torch.tensor([[-1,-1,1],[1,1,0],[0,-1,-1]])
        t = targets(y,torch.zeros_like(y,dtype=torch.bool))
        self.assertEqual(t[:,0,1].tolist(),[1.,0.,1.])
        self.assertEqual(t[:,1,2].tolist(),[0.,1.,0.])
        self.assertEqual(t[:,3,2].tolist(),[0.,1.,0.])

    def test_verified_correction_requires_stronger_proposal(self):
        result = dict(binding=torch.tensor([[[1.,2.]]]),corrected=torch.tensor([[[5.,0.]]]),
                      valid=torch.tensor([[-1.]]))
        self.assertEqual(program_ids(result).item(),0)
        result["valid"].fill_(1.)
        self.assertEqual(program_ids(result).item(),1)
        result["valid"].fill_(-1.)
        result["corrected"] = torch.tensor([[[.2,0.]]])
        self.assertEqual(program_ids(result).item(),1)

    def test_both_paths_must_resolve(self):
        def plan(db,q,adaptive):
            role,name,birth = ("director","Ada","1980-01-01") if "director" in q else ("musicComposer","Ben","1979-12-12")
            text = f"Echo [{role}] {name}\n{name} [birthDate] {birth}"
            return LoopResult("loop","source",text,(len(text)-10,len(text)),2,"ok",None,2,
                              (role,"birthDate"),(),(("Echo",role,name),(name,"birthDate",birth)))
        loop = SimpleNamespace(plan=plan)
        q = "Who was born earlier, the director of Echo or the composer of Echo?"
        self.assertEqual(compare_births(loop,None,q).render()["answer"],"Ben")
        self.assertEqual(compare_births(loop,None,q.replace("earlier","later")).render()["answer"],"Ada")
        loop.plan = lambda db,q,adaptive: None if "director" in q else plan(db,q,adaptive)
        self.assertIsNone(compare_births(loop,None,q).bounds)
        self.assertIsNone(compare_births(loop,None,"Who was born earlier, Ben or Ada?"))
