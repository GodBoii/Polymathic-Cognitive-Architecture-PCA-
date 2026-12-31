"""Score frozen checkpoints with identical comparisons, exact-match audits and CUDA timing."""
from pathlib import Path
import hashlib
import json
import re
import statistics

import pyarrow.parquet as pq
import torch

from data_pipeline.meaning_holdout import SHA
from data_pipeline.meaning_pairs import encode,natural,spans,contrast
from model_core.meaning_qa import inspect,restore
from train.meaning_settings import counts
from train.semantic_loop import support


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def duplicate_check(root,claims):
    folder = root/"meaning"
    seen = set()
    for task in ("mnli","qnli"):
        seen.update(norm(row[0][0]) for row in natural(folder,task,False))
    seen.update(norm(row[0][0]) for row in spans(root,False))
    seen.update(norm(row[0][0]) for _,row in contrast(False))
    return [norm(c) in seen for c in claims]


def binary_report(scores,gold,t):
    good = scores.ge(t)==gold
    return dict(n=len(gold),correct=int(good.sum()),positives=int(gold.sum()),
                true_pos=int(good[gold].sum()),true_neg=int(good[~gold].sum()),
                balanced=float((good[gold].float().mean()+good[~gold].float().mean())/2))


@torch.inference_mode()
def science(net,rows,settings,duplicates):
    x = torch.tensor([encode(r["sentence2"],r["sentence1"]) for r in rows],device="cuda")
    labels = {"entails":True,"entailment":True,"neutral":False}
    y = torch.tensor([labels[r["gold_label"]] for r in rows],device="cuda")
    keep = torch.tensor([not b for b in duplicates],device="cuda")
    predictions = {}
    def infer(reset):
        return torch.cat([support(*net(batch,reset=reset)) for batch in x.split(192)])
    times = {True:[],False:[]}
    for index in range(12):
        for reset in ((True,False) if index%2 else (False,True)):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            scores = infer(reset)
            end.record()
            end.synchronize()
            if index>=2:
                times[reset].append(start.elapsed_time(end))
            predictions[reset] = scores
    for reset,values in predictions.items():
        print("science",dict(reset=reset,ms=statistics.median(times[reset]),
              all=binary_report(values,y,settings["nli"]),
              clean=binary_report(values[keep],y[keep],settings["nli"])),flush=True)
    a,b = [predictions[k].ge(settings["nli"]).eq(y) for k in (True,False)]
    print("carry gains/losses",int((b&~a).sum()),int((a&~b).sum()),flush=True)


def run(root):
    torch.set_num_threads(2)
    folder = root/"meaning"
    state = json.loads((folder/"frozen.json").read_text())
    if digest(folder/"meaning.pt")!=state["weights"] or digest(folder/"snli_format-test.parquet")!=SHA:
        raise ValueError("Checkpoint or reporting set changed")
    if digest(folder/"reserved.json")!="b36ed56d0543debef1956686443caa4492219b30a4fa0576d1196a614a683039":
        raise ValueError("Reserved questions changed")
    web = json.loads((folder/"reserved.json").read_text())
    rows = pq.read_table(folder/"snli_format-test.parquet",columns=["sentence1","sentence2","gold_label"]).to_pylist()
    overlap = duplicate_check(root,[r["sentence2"] for r in rows]+[q for q,_,_ in web])
    print("overlapping claims and questions",sum(overlap[:len(rows)]),sum(overlap[len(rows):]),flush=True)
    net = restore(folder,"cuda")
    science(net,rows,state,overlap[:len(rows)])
    traces = list(map(json.loads,(folder/"reserved-traces.jsonl").read_text(encoding="utf8").splitlines()))
    for reset in (True,False):
        results = []
        for (q,truth,_),(question,parent,trace) in zip(web,traces,strict=True):
            if q!=question:
                raise ValueError("Question mismatch")
            results.append((truth,parent,inspect(net,q,trace,reset)))
        print("web",reset,counts(results,state["qa"]),flush=True)
        if any(overlap[len(rows):]):
            print("web clean",counts([r for r,d in zip(results,overlap[len(rows):]) if not d],state["qa"]))


if __name__=="__main__":
    run(Path("train/runs"))
