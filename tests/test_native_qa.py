import sqlite3
import unittest

import torch

from data_pipeline.native_facts import claims
from model_core.article_search import Sections,interpret,queries,windows
from model_core.native_paths import Facts,plan
from model_core.native_policy import Policy,decide,route
from model_core.native_reader import choices,verified
from model_core.native_search import Retriever,ids,kind
from model_core.native_votes import Votes,choose,pool


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.facts = Facts.__new__(Facts)
        self.facts.local = sqlite3.connect(":memory:")
        self.facts.local.execute("CREATE TABLE facts(subject TEXT COLLATE NOCASE,kind,value,proof,url)")
        for attr in ("objects","dates"):
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE facts(key,subject,kind,object)")
            setattr(self.facts,attr,db)
        self.addCleanup(self.facts.close)

    def test_snapshot_dates(self):
        self.assertFalse(list(claims("Ada Gray","Ada Gray (1 May 1988 â€“ 1 May 2033) was a writer.")))
        self.assertFalse(list(claims("Ada Gray","Ada Gray (born 31 February 1988) is a writer.")))
        self.assertEqual(list(claims("Ada Gray","Ada Gray (born 1 May 1988) is a writer."))[0][:2],
                         ("birth_year","1988"))

    def test_negative_attribution(self):
        for sentence in ("Echo is a film not directed by Alba Reed.",
                         "Echo is a sequel to a film directed by Alba Reed.",
                         "Another is a film directed by Alba Reed."):
            self.assertFalse(list(claims("Echo",sentence)))

    def test_verified_chain_and_conflict(self):
        q = "What year was the director of Night Song born?"
        self.facts.local.execute("INSERT INTO facts VALUES ('Night Song','directed_by','Ada Gray','a','u')")
        self.assertEqual(route(q,self.facts)["reason"],"missing link")
        self.facts.dates.execute("INSERT INTO facts VALUES ('ada gray','Ada Gray','birthDate','1988-04-02')")
        result = route(q,self.facts)
        self.assertEqual(result["answer"],"1988")
        self.assertEqual(result["steps"][0]["value"],result["steps"][1]["subject"])
        self.facts.local.execute("INSERT INTO facts VALUES ('Ada Gray','birth_year','1987','b','v')")
        self.assertEqual(route(q,self.facts)["reason"],"competing claims")

    def test_no_second_hop_identity_substitution(self):
        self.facts.local.execute("INSERT INTO facts VALUES ('Echo','written_by','Ada','a','u')")
        self.facts.dates.execute("INSERT INTO facts VALUES ('ada','Ada (musician)','birthDate','1999-01-01')")
        self.assertIsNone(route("What year was the author of Echo born?",self.facts)["answer"])

    def test_unsupported_and_cycles(self):
        self.assertIsNone(route("Who is the current director of Echo?",self.facts)["answer"])
        self.facts.local.execute("INSERT INTO facts VALUES ('Echo','written_by','Echo','a','u')")
        self.assertEqual(self.facts.execute(plan("Who wrote Echo?"))["reason"],"cycle")

    def test_windows_and_article_offsets(self):
        body = "Heading\n"+"a line of source text "*140
        chunks = list(windows(body))
        self.assertGreater(len(chunks),3)
        for i,text in chunks:
            self.assertEqual(body[i:i+len(text)],text)
            self.assertLessEqual(len(text),800)
        self.assertEqual(chunks[-1][0]+len(chunks[-1][1]),len(body))

    def test_fts_rewrite_and_late_passage(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""CREATE TABLE docs(id INTEGER PRIMARY KEY,title,body,url);
            CREATE VIRTUAL TABLE search USING fts5(title,body,detail=column);""")
        text = "The introduction to Echo Lake.\n"*3+"Echo Lake was written by Ada Gray."
        db.execute("INSERT INTO docs VALUES (1,'Echo Lake',?,'source')",(text,))
        db.execute("INSERT INTO search(rowid,title,body) VALUES(1,'Echo Lake',?)",(text,))
        q = "Who wrote Echo Lake?"
        goal = interpret(q)
        self.assertEqual(len(queries(goal)),2)
        engine = Sections(db,Retriever().eval())
        docs,_ = engine.rank(q,goal,engine.search(goal))
        self.assertTrue(any(d["start"]>0 and "Ada" in d["context"] for d in docs))

    def test_no_echo_or_invalid_type(self):
        doc = dict(context="Echo Lake by Ada")
        self.assertFalse(verified("Who wrote Echo Lake?",doc,0,9))
        self.assertFalse(verified("What year was Echo Lake written?",doc,13,16))
        self.assertEqual(kind("1998"),0)
        self.assertEqual(ids("Echo Lake"),ids("echo lake"))

    def test_empty_evidence(self):
        trace = dict(role="open",anchors=[],cues=[],articles=0,docs=[],spans=[])
        self.assertIsNone(decide(trace,Policy(),0.)["answer"])

    def test_one_vote_per_url(self):
        trace = dict(docs=[dict(source="same",semantic_top=True)]*2,
                     spans=[dict(document=i,answer="Ada",features=[.6]+[0]*11) for i in range(2)])
        self.assertEqual(next(choices(trace))["vector"][-2],.25)

    def test_combined_ranking_verifies_offsets(self):
        doc = dict(context="Echo by Ada",title="Echo",source="u",start=301,semantic_top=True,lexical=False)
        row = dict(answer="Ada",features=[.5]+[0]*11,document=0,bounds=[8,11])
        trace = dict(role="author",anchors=["echo"],cues=["written"],articles=1,docs=[doc],spans=[row])
        net = Votes()
        self.assertEqual(choose(trace,net,0.)["article_span"],[309,312])
        self.assertIsNone(choose(trace,net,1.)["answer"])
        row["bounds"] = [8,10]
        with self.assertRaises(ValueError):
            choose(trace,net,0.)

    def test_same_source_does_not_inflate_source_count(self):
        doc = dict(context="Echo by Ada",title="Echo",source="u",start=0,semantic_top=True,lexical=True)
        row = dict(answer="Ada",features=[.5]+[0]*11,document=0,bounds=[8,11])
        trace = dict(role="author",anchors=["echo"],cues=[],articles=1,docs=[doc],spans=[row,row])
        options,x = pool(trace)
        self.assertEqual(len(options),1)
        self.assertEqual(float(x[0,-2]),.25)

    def test_padding_cannot_win(self):
        net = Policy()
        x = torch.ones(1,2,14)
        scores = net(x,torch.tensor([[True,False]]))
        self.assertLess(scores[0,-1].item(),-1000)
