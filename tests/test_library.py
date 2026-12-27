from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from data_pipeline.encyclopedia import chunks
from model_core.biography import dated_fact
from model_core.evidence_rank import choose
from model_core.library import retrieve
from model_core.timeline import Timeline
from scripts.local_planner import run
from train.private_tasks import partition,matrix


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE docs(id INTEGER PRIMARY KEY,title TEXT,passage TEXT,url TEXT,lead INTEGER);
            CREATE VIRTUAL TABLE search USING fts5(title,passage,content='docs',content_rowid='id',
                                                  tokenize='porter unicode61');
            INSERT INTO docs VALUES(1,'Ari Bell','Ari Bell (1 May 1912 – 2 March 1991) was a painter.','a',1);
            INSERT INTO docs VALUES(2,'Teo Luna','Teo Luna (born 31 August 1985) is an architect.','b',1);
            INSERT INTO docs VALUES(3,'Tia','Tia (31 April 1913 – 9 May 2000) was a painter.','c',1);
            INSERT INTO search(search) VALUES ('rebuild');
        """)

    def test_derived_date(self):
        def ask(q):
            return dated_fact(self.db,q).render()["answer"]
        self.assertEqual(ask("Who was born earlier, Teo Luna or Ari Bell?"),"Ari Bell")
        self.assertEqual(ask("When was Teo Luna born?"),"31 August 1985")
        self.assertEqual(ask("How old was Ari Bell when he died?"),"78")
        self.assertEqual(ask("What year did Ari Bell die?"),"1991")
        self.assertIsNone(dated_fact(self.db,"When did Teo Luna die?"))
        self.assertIsNone(dated_fact(self.db,"When was Tia born?"))

    def test_search(self):
        hits = retrieve(self.db,"Who is the architect Teo Luna?")
        self.assertEqual(hits[0]["source"],"b")
        self.assertEqual(retrieve(self.db,"where is the"),[])
        self.assertEqual(retrieve(self.db,'zzxx" OR *'),[])
        self.assertEqual(len(list(chunks("Heading\n"+"Simple long sentence. "*70))),3)

    def test_mismatched_year_abstains(self):
        memory = Timeline.__new__(Timeline)
        memory.ids = {"ari bell":0}
        memory.rows = [["Ari Bell"]]
        scores = torch.zeros(1,2,524)
        scores[0,0,412] = 1
        scores[0,1,491] = 1
        memory.model = lambda _:scores
        self.assertIsNotNone(memory.verified(self.db,"Ari Bell"))
        scores[0,1,492] = 2
        self.assertIsNone(memory.verified(self.db,"Ari Bell"))
        self.assertIsNone(memory.plan(self.db,"Who lived longer, Ari Bell or Teo Luna?").render()["answer"])

    def test_ambiguous_votes(self):
        def candidate(name):
            return dict(doc=dict(source=name,context=name,title=name,rank=1.,coverage=1.),
                        bounds=(0,len(name)),answer=name,peak=.9,confidence=.8,allowed=True)
        weights = dict(coef=torch.zeros(24),bias=2.)
        q = "Who directed the movie?"
        a,b = candidate("Alex"),candidate("Maria")
        self.assertIsNone(choose(q,[a,b],weights,.5).render()["answer"])
        self.assertEqual(choose(q,[a],weights,.5).render()["answer"],"Alex")
        a["allowed"] = False
        self.assertIsNone(choose(q,[a],weights,.5).render()["answer"])


class PlannerTests(unittest.TestCase):
    def test_no_cross_thread_duplicates(self):
        rows = [[i,[i],[],[],0] for i in range(30)] + [[i,[2],[],[],0] for i in range(30)]
        train,test = partition(rows)
        self.assertFalse({r[0] for r in train}&{r[0] for r in test})
        self.assertFalse({tuple(r[1]) for r in train}&{tuple(r[1]) for r in test})

    def test_invalid_features(self):
        with self.assertRaises(ValueError):
            matrix([[0,[-1],[0],[0],1]],dict(v=["test"],actions=["inspect"]))

    def test_observe_only(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"train/runs/private"
            folder.mkdir(parents=True)
            artifact = dict(schema=dict(v=["git","files"],actions=["version","inspect","edit"]),
                            prior=torch.full((5,),.9),weight=torch.zeros(5,3))
            torch.save(artifact,folder/"planner.pt")
            with patch("scripts.local_planner.subprocess.run") as command:
                command.return_value.stdout = b""
                task = "git status and files && do something else"
                self.assertIsNone(run(task,root)["answer"])
                command.assert_not_called()
                report = run(task,root,True)
                self.assertEqual(set(report["observations"]),{"version","inspect"})
                self.assertEqual(command.call_args.args[0],
                                 ["git","--no-optional-locks","status","--porcelain","--untracked-files=normal"])
