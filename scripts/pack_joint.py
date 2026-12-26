"""Build a separate joint checkpoint with recalibrated rejection and refreshed retrieval."""
import json
from pathlib import Path
import random

import sentencepiece as spm
import torch

from data_pipeline.omni_fetch import checksum
from data_pipeline.reference_graph import build
from model_core.joint import JointPCA
from model_core.workspace import decision
from scripts.semantic_memory import vector
from train.calibrate_workspace import operating_point
from train.grounded_media import fit
from train.joint import prepare,mix,shortlist
from train.workspace import examples


@torch.no_grad()
def measure(model,rows,sp):
    chunks = []
    for i in range(0,len(rows),32):
        x,q,p,gold,pos = prepare(mix(rows,i,32,32),sp,"cuda")
        trace,pairs,dense,valid = model.analyze(x,q,p)
        winner,confidence = decision(trace)
        target = shortlist(gold,pairs,valid)
        chosen = target.gather(1,winner[:,None]).flatten()
        first = target[:,0]
        rank,check,_ = trace[-1]
        without = rank-.2*torch.nn.functional.logsigmoid(check)
        unverified = target.gather(1,without.argmax(1,keepdim=True)).flatten()
        chunks.append(torch.stack((confidence,chosen,pos,first,unverified,target[:,:8].any(1)),1))
    return torch.cat(chunks).T


def summarize(data,threshold):
    confidence,correct,positive,first,unverified,top8 = data
    keep = confidence>=threshold
    return dict(threshold=threshold,accepted=int((positive*keep).sum()),correct=int((correct*keep).sum()),
                false_accept=int(((1-positive)*keep).sum()),without_check=int(unverified.sum()),
                rescued=int(((1-first)*correct).sum()),spoiled=int((first*(1-correct)).sum()),
                top8=int(top8.sum()))


def pack(root):
    torch.set_num_threads(2)
    folder = root/"joint"
    state = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
    model = JointPCA(**state["config"])
    model.load_state_dict(state["model"])
    model.eval().cuda()
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    _,dev,test = examples(root,sp)
    del _
    for rows in (dev,test):
        random.Random(82).shuffle(rows)
    stats = measure(model,dev,sp)
    confidence,hit,pos = stats[:3]
    threshold = operating_point(confidence,hit.bool(),pos.bool())
    state["strict_threshold"] = threshold
    print(json.dumps(dict(dev_strict=summarize(stats,threshold))),flush=True)
    test_stats = measure(model,test,sp)
    print(json.dumps(dict(test_strict=summarize(test_stats,threshold),
                          default=summarize(test_stats,model.threshold.item()))),flush=True)
    source = root/"recovery"
    if checksum(source/"evidence.sqlite")!=state["evidence"]:
        raise ValueError("Evidence database changed since training")
    memory = torch.load(source/"semantic.pt",weights_only=True,map_location="cpu")
    rows = memory["rows"]
    keys = torch.cat([vector(sp,model.recall,[r[0] for r in rows[i:i+64]]).cpu()
                      for i in range(0,len(rows),64)])
    state["semantic"] = dict(rows=rows,keys=keys)
    state["reference"] = build(folder)
    state["matcher"] = fit(model,sp,root)
    state["database"] = (source/"evidence.sqlite").read_bytes()
    torch.save(state,folder/"pca.tmp")
    (folder/"pca.tmp").replace(folder/"pca.pt")
    print("Ready",checksum(folder/"pca.pt"),flush=True)


if __name__=="__main__":
    pack(Path("train/runs"))
