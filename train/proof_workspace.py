"""Train PCA Deliberation on source votes and intermediate states from successful chains."""
from pathlib import Path
import json
import random

import torch
from torch.nn import functional as F

from data_pipeline.evidence import normalize
from data_pipeline.typed_facts import key
from model_core.claim_encoder import FIELDS,Language
from model_core.native_paths import Facts,Plan
from model_core.proof_workspace import ProofWorkspace,evidence,graph_candidate,question_state,tensors
from model_core.rediscovery import ACTIONS,merge
from train.retry_policy import records


def passages(folder,language):
    for q,truth,trace,branches in records(folder,"train"):
        for a in ACTIONS:
            trace = merge(trace,branches[a])
        intent = language.interpret(q)
        rows = evidence(trace,intent,language)
        if rows:
            yield question_state(intent,0),rows,set(map(normalize,truth))


def chains(root):
    folder = root/"native"
    exclude = {s for name in ("blind","check") for _,_,s in
               json.loads((folder/f"web-{name}.json").read_text(encoding="utf8"))}
    facts = Facts(root)
    try:
        titles = facts.local.execute("SELECT DISTINCT subject FROM facts WHERE kind='directed_by' ORDER BY subject")
        n = 0
        for title, in titles:
            plan = Plan(title,("director","birthYear"))
            result = facts.execute(plan)
            if not result["answer"] or any(key(s["subject"]) in exclude for s in result["steps"]):
                continue
            n += 1
            for depth,step in enumerate(result["steps"],1):
                name,field,value = step["subject"],step["relation"],step["value"]
                links = list(facts.links(name,field,depth>1))
                item = graph_candidate(name,field,value,links,depth,1.)
                wrong = graph_candidate(name,field,"[withheld]",links,depth,1.)
                distribution = [float(k==field) for k in FIELDS]
                state = distribution+[depth/4,1.]
                yield state,[item,wrong],{normalize(value)}
                yield state,[wrong],set()
            if n>=300:
                break
    finally:
        facts.close()


def run(root):
    torch.manual_seed(334)
    torch.set_num_threads(2)
    rng = random.Random(334)
    folder = root/"native"
    rows = list(passages(folder,Language(folder)))
    print("passages",len(rows),flush=True)
    rows += list(chains(root))
    print("including steps and corrupted controls",len(rows),flush=True)
    model = ProofWorkspace().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for epoch in range(10):
        rng.shuffle(rows)
        total = 0.
        for i in range(0,len(rows),48):
            part = rows[i:i+48]
            x,mask,q = tensors([(s,r) for s,r,_ in part],"cuda")
            target = torch.zeros_like(mask)
            for j,(_,opts,truth) in enumerate(part):
                target[j,:len(opts)] = torch.tensor([normalize(r["answer"]) in truth for r in opts])
            rank,check,related = model(x,mask,q)[-1]
            positive = target.any(1)
            mass = (rank.softmax(1)*target).sum(1)
            rank_loss = -(mass.clamp_min(1e-8).log()*positive).mean()
            binary = F.binary_cross_entropy_with_logits(check,target.float(),reduction="none")
            review = ((binary*(1+5*target.float())*mask).sum(1)/mask.sum(1)).mean()
            loss = rank_loss+review+F.binary_cross_entropy_with_logits(related,positive.float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        print(epoch+1,round(total,3),flush=True)
    torch.save(model.cpu().state_dict(),folder/"proof.tmp")
    (folder/"proof.tmp").replace(folder/"proof.pt")


if __name__=="__main__":
    run(Path("train/runs"))
