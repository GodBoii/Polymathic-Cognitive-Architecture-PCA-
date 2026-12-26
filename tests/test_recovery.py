import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from data_pipeline.evidence import normalize, retrieve
from model_core.reader import Reader, batch, features, span
from model_core.recall import Recall
from train.bridge import Bridge
from train.landing import transition, worlds
from train.media_residual import Correction
from train.span_policy import objective, reward
from scripts.semantic_memory import rank, terms


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)
        torch.manual_seed(88)

    def test_padding_and_halt(self):
        model = Reader().eval()
        a = features("Only two items.", "How many?")
        b = features("The train left in the morning.", "When was the departure?")
        solo = model(*batch([a],"cpu"), tolerance=2)
        pair = model(*batch([a,b],"cpu"))
        self.assertEqual(len(solo),2)
        self.assertEqual(len(pair),4)
        torch.testing.assert_close(solo[-1][0],pair[1][0,:,:len(a[0])])
        self.assertTrue((pair[-1][0,:,len(a[0]):]<-1000).all())

    def test_span_is_ordered_and_limited(self):
        scores = torch.zeros(2,2,60)
        scores[0,0,9] = 8
        scores[0,1,3] = 5
        scores[1,0,0] = 6
        scores[1,1,50] = 9
        first,last = span(scores).T
        self.assertTrue(((last>=first) & (last-first<32)).all())

    def test_decoder_has_no_future_access(self):
        model = Recall().eval()
        x = torch.tensor([[1,4,5,6,3]])
        z,k,_ = model.think(x)
        a = model.decode(x,z,k,torch.tensor([[1,4,7]]))[0]
        b = model.decode(x,z,k,torch.tensor([[1,4,9]]))[0]
        torch.testing.assert_close(a[:,:2],b[:,:2])
        torch.testing.assert_close(a.exp().sum(-1),torch.ones(1,3))
        self.assertTrue(torch.isfinite(model(x,torch.tensor([[4,2,3]]))))
        torch.testing.assert_close(z,model.think(x[:,:4])[0])
        self.assertEqual(model.think(x,tolerance=2)[2],2)

    def test_corrections_are_identity_at_init(self):
        z = torch.randn(2,4,16)
        for kind,shape in [("scene",(2,3,128,128)),("speech",(2,129,49)),("video",(2,4,3,64,64))]:
            base = torch.rand(shape)
            torch.testing.assert_close(Correction(16,kind)(base,z),base)
        state = torch.randn(2,128)
        torch.testing.assert_close(Bridge(16)(state,z),state)

    def test_physics(self):
        states = torch.tensor([[0,1,2,1,1,3,3],[0,1,3,4,4,1,1],[1,1,4,4,4,1,1]])
        out, reward, done = transition(states,torch.tensor([1,1,0]))
        self.assertEqual(done.tolist(),[True,False,True])
        self.assertEqual(out[:,:3].tolist(),[[1,1,1],[0,1,2],[1,1,3]])
        self.assertGreater(reward[0],reward[2])
        train,test = worlds()
        self.assertFalse(set(map(tuple,train.tolist())).intersection(map(tuple,test.tolist())))

    def test_span_reward_and_gradients(self):
        labels = torch.tensor([[1,2],[1,2],[1,2]])
        values = reward(torch.tensor([[1,2],[0,1],[3,3]]),labels)
        torch.testing.assert_close(values,torch.tensor([1.,.25,0.]))
        scores = torch.randn(3,2,4,requires_grad=True)
        objective(scores,labels).backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(scores.grad.norm(),0)

    def test_retrieval_preserves_sources_and_rejects_ambiguity(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"facts.sqlite"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE facts(query,answer,lang,origin);
                CREATE VIRTUAL TABLE passages USING fts5(text,origin UNINDEXED);
                INSERT INTO facts VALUES ('color','red','en','a'), ('farbe','rot','de','a');
                INSERT INTO facts VALUES ('bank','river','en','b'), ('bank','cash','en','c');
                INSERT INTO passages VALUES ('An owl eats mice.','d');
            """)
            db.close()
            self.assertEqual(normalize(" Color? "), "color")
            self.assertEqual(retrieve(path,"Color?","de")["answer"],"rot")
            self.assertIsNone(retrieve(path,"bank"))
            self.assertEqual(retrieve(path,"owl mice")["source"],"d")
            self.assertIsNone(retrieve(path,"unrelated"))

    def test_rare_terms_override_generic_similarity(self):
        queries = ["how tall is the tower"]
        docs = [terms(q) for q in ("how tall is the tower", "how tall is the tree",
                                   "how tall is the building")]
        scores = rank(queries,torch.tensor([[.6,.7,.8]]),docs)
        self.assertEqual(scores.argmax().item(),0)
