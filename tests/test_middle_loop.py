import sqlite3
import unittest

import torch
from torch import nn

from data_pipeline.datable import records
from data_pipeline.loop_questions import LABELS,programs,mask_subject
from model_core.edge_loop import EdgeLoop
from model_core.loop_query import decode,follow
from model_core.loop_rank import LoopRank
from model_core.middle_loop import MiddleLoop


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.linear = nn.Linear(8,8)

    def forward(self,x,key_padding_mask):
        self.calls += 1
        return x+self.linear(x.masked_fill(key_padding_mask[...,None],0.).mean(1,keepdim=True))


class MiddleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)

    def test_tied_middle_and_frozen_gradients(self):
        for mode in ("residual","direct","gated"):
            net = MiddleLoop(8,9,4)
            blocks = nn.ModuleList(Block() for _ in range(4)).requires_grad_(False)
            ids = torch.tensor([[1,2,0]])
            trace = net(blocks,ids,mode,3)
            self.assertEqual(len(trace),3)
            trace[-1].square().mean().backward()
            self.assertGreater(net.adapter[0].weight.grad.norm().item(),0.)
            self.assertTrue(all(p.grad is None for p in blocks.parameters()))
            for b in blocks:
                b.calls = 0
            net.eval()
            net(blocks,ids,mode,3)
            self.assertEqual([b.calls for b in blocks],[1,3,3,1])

    def test_adaptive_and_bounds(self):
        net = MiddleLoop(8,9,4).eval()
        blocks = [Block() for _ in range(4)]
        ids = torch.ones(1,2,dtype=torch.long)
        with torch.no_grad():
            net.readout[-1].weight.zero_()
            net.readout[-1].bias[1] = 25
        self.assertEqual(len(net(blocks,ids,"gated",5,True)),2)
        for n in (0,7):
            with self.assertRaises(ValueError):
                net(blocks,ids,"gated",n)
        with self.assertRaises(ValueError):
            net(blocks,ids.expand(2,-1),adaptive=True)

    def test_path_partition_and_subject(self):
        a,b,c = map(set,programs())
        self.assertFalse(a&b or b&c or a&c)
        title,_ = mask_subject("What is the birth name of the director of A Tale of Two Cities?")
        self.assertEqual(title,"A Tale of Two Cities")
        self.assertIsNone(mask_subject("What do you know about Echo?"))
        self.assertFalse(decode(torch.zeros(4,len(LABELS))))
        bad = torch.eye(len(LABELS))[[1,0,2,0]]*20
        self.assertFalse(decode(bad))

    def test_edge_order_and_unknown(self):
        net = EdgeLoop(4,4)
        with torch.no_grad():
            net.key.weight.copy_(torch.eye(4)*6)
            net.query.weight.copy_(torch.eye(4)*6)
        edges = torch.tensor([[[1,1,2],[1,3,4],[2,2,3]]])
        for relations,expected in [([1,2],[2,3]),([2,1],[0,0]),([1,0],[2,2])]:
            scores = net(torch.tensor([1]),torch.tensor([relations]),edges,5)
            self.assertEqual(scores.argmax(2).tolist(),[expected])
            torch.testing.assert_close(scores.sum(2),torch.ones(1,2))

    def test_same_name_and_multiple_values(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE facts(key,subject,kind,object)")
        db.executemany("INSERT INTO facts VALUES(?,?,?,?)",[
            ("echo","Echo","director","Ada Lee"),("ada lee","Ada Lee","birthName","Ada Lake"),
            ("ada lee","Ada Lee (actor)","birthName","Ada Other")])
        net = EdgeLoop(len(LABELS),len(LABELS))
        with torch.no_grad():
            for table in (net.key,net.query):
                table.weight.copy_(torch.eye(len(LABELS))*10)
        def run():
            return follow(db,db,net,"Echo",("director","birthName"),3)
        self.assertEqual(run().render()["answer"],"Ada Lake")
        db.execute("INSERT INTO facts VALUES ('echo','Echo (film)','director','Eli May')")
        self.assertIsNone(run().bounds)

    def test_date_quality(self):
        line = b'<http://dbpedia.org/resource/Ada_Lee> <http://dbpedia.org/ontology/birthDate> "2000-02-29"^^<http://www.w3.org/2001/XMLSchema#date> .'
        self.assertEqual(list(records([line,line.replace(b"2000",b"2001")])),
                         [("ada lee","Ada Lee","birthDate","2000-02-29")])

    def test_disagreeing_memory_blocks_a_date(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE facts(key,subject,kind,object)")
        db.execute("INSERT INTO facts VALUES ('ada lee','Ada Lee','birthDate','2000-02-29')")
        answer = follow(db,db,None,"Ada Lee",("birthDate",),3,lambda name:(1999,2010))
        self.assertIsNone(answer.bounds)
        self.assertIn("disagree",answer.reason)

    def test_rank_mask_and_order(self):
        net = LoopRank(5,8).eval()
        with torch.no_grad():
            net.output[-1].weight.normal_()
        x = torch.randn(1,3,5)
        valid = torch.tensor([[True,True,False]])
        prior = torch.randn(1,3)
        result = net(x,valid,prior,3)[-1]
        self.assertTrue(result[0,2].isneginf())
        perm = [1,0,2]
        x[0,2] = 500
        swapped = net(x[:,perm],valid,prior[:,perm],3)[-1]
        torch.testing.assert_close(swapped,result[:,perm])
