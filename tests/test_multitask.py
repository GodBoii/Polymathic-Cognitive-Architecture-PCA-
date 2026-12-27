import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from data_pipeline.relations import extract
from data_pipeline.trajectories import encode,split_rows
from model_core.fact_graph import FactGraph
from model_core.multitask import MultitaskPCA,BEGIN,FAILED,ACTIONS
from scripts.private_agent import workspace


class MultitaskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)

    def test_entity_evidence_path(self):
        sentences = ["Mira was born in Port City.", "Port City is the capital of Amber."]
        edges = [(*next(extract(text)),str(i)) for i,text in enumerate(sentences)]
        graph = FactGraph(edges)
        q = "What is the birthplace of Mira the capital of?"
        self.assertEqual(graph.plan(q).render()["answer"],"Amber")
        self.assertEqual(graph.plan(q).steps,2)
        edges.append(("Mira","born_in","Oslo","Mira was born in Oslo","c"))
        self.assertIsNone(FactGraph(edges).plan(q).render()["answer"])
        self.assertFalse(list(extract("Mira was not born in Oslo.")))
        self.assertFalse(list(extract("She was born in Oslo.")))

    def test_failed_events_do_not_become_actions(self):
        rows = [[0,[0],[1],[0,7,2],0,0],[1,[2],[1],[1]*64,1,1]]
        _,history,y,_ = encode(rows,4,"cpu")
        self.assertEqual(history[0,:4].tolist(),[BEGIN,0,FAILED,2])
        self.assertEqual(y[0,:4].tolist(),[0,-100,2,ACTIONS.index("stop")])
        self.assertEqual(y[1,-1].item(),-100)

    def test_split(self):
        rows = [[i,[i],[],[],1,0] for i in range(30)]+[[i,[1],[],[0],1,0] for i in range(30)]
        a,b=split_rows(rows)
        self.assertFalse({r[0] for r in a}&{r[0] for r in b})
        self.assertFalse({tuple(r[1]) for r in a}&{tuple(r[1]) for r in b})

    def test_shared_gradient_and_causality(self):
        m = MultitaskPCA(64,2,6,8).eval()
        state = torch.rand(2,9)
        events = torch.tensor([[BEGIN,1,7],[BEGIN,2,3]])
        first = m.actions(state,events)[0]
        torch.testing.assert_close(first[:,:1],m.actions(state,events[:,:1])[0])
        ids = torch.tensor([1,3])
        other = torch.tensor([2,5])
        torch.testing.assert_close(m.compare_years(ids,other),-m.compare_years(other,ids))
        for loss in (first.mean(),m.compare_years(ids,other).mean(),
                     m.support_scores(torch.tensor([[1,4,2],[1,5,2]]),torch.rand(2,24)).mean()):
            g, = torch.autograd.grad(loss,m.workspace.refine.weight_ih)
            self.assertGreater(float(g.norm()),0)

    def test_policy_never_executes_arbitrary_actions(self):
        with patch("scripts.private_agent.next_action",return_value={"edit":.95,"inspect":.03,"version":.02}),\
             patch("scripts.private_agent.inspect",return_value="observed") as inspect,\
             patch("scripts.private_agent.version") as version:
            session = SimpleNamespace()
            self.assertIsNone(workspace(session,"edit files",Path.cwd())["answer"])
            result = workspace(session,"edit files",Path.cwd(),execute=True)
            self.assertEqual(result["observations"],{"inspect":"observed"})
            inspect.assert_called_once()
            version.assert_not_called()

    def test_failure_reaches_next_decision(self):
        with patch("scripts.private_agent.next_action",return_value={"version":.9,"inspect":.1}) as policy,\
             patch("scripts.private_agent.version",side_effect=OSError("local path")),\
             patch("scripts.private_agent.inspect",return_value="counted"):
            result = workspace(SimpleNamespace(),"git and project files",Path.cwd(),execute=True)
            self.assertEqual(result["answer"],"counted")
            self.assertEqual(result["failures"],{"version":"OSError"})
            self.assertEqual(policy.call_args.args[2],["failed","inspect"])
