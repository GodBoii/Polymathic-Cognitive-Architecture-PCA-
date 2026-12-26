"""Locate losses between passage encoding, candidate generation, ordering and acceptance."""
from collections import Counter
import json
from pathlib import Path
import random

import torch
from torch.nn.utils.rnn import pad_sequence

from model_core.inference import Session
from model_core.joint import JointPCA
from model_core.reader import batch, features
from model_core.workspace import proposals, decision
from train.workspace import examples


@torch.inference_mode()
def audit(session, rows):
    counts = Counter()
    margins = []
    model = session.model
    for i in range(0,len(rows),48):
        chunk = rows[i:i+48]
        items = [features(p,q) for p,q,_ in chunk]
        x,q = batch(items,session.device)
        prompts = pad_sequence([torch.tensor(session.sp.encode("Question: "+s+"\nAnswer:",add_bos=True))
                                for _,s,_ in chunk],batch_first=True,padding_value=3).to(session.device)
        history, pairs = model(x,q,prompts)
        winner,confidence = decision(history,session.power)
        if isinstance(model,JointPCA):
            valid,more = history[-1][0].gt(-1000),pairs
        else:
            trace,values,_ = model.reader.inspect_passage(x,q)
            _,valid,more = proposals(trace,x,q,values,32)
        scores,checker,_ = history[-1]
        raw = scores.tolist()
        for j,((p,question,answer),item,indices,pool,mask,w,c) in enumerate(zip(
                chunk,items,pairs.tolist(),more.tolist(),valid.tolist(),winner.tolist(),confidence.tolist())):
            words = item[2]
            def text(pair):
                a,b = pair
                return p[words[a].start():words[b].end()]
            matches = [k for k,pair in enumerate(indices) if mask[k] and text(pair)==answer]
            counts["n"] += 1
            counts["in32"] += any(ok and text(pair)==answer for ok,pair in zip(mask,pool))
            if not matches:
                counts["missing"] += 1
                continue
            counts["in8"] += matches[0]<8
            counts["multiple_gold"] += len(matches)>1
            counts["first"] += 0 in matches
            counts["correct"] += w in matches
            counts["rescued"] += w in matches and 0 not in matches
            counts["spoiled"] += w not in matches and 0 in matches
            counts["rejected_correct"] += w in matches and c<model.threshold.item()
            if w in matches:
                continue
            counts["available_miss"] += 1
            counts["accepted_miss"] += c>=model.threshold.item()
            counts["checker_prefers_gold"] += max(checker[j,k].item() for k in matches)>checker[j,w].item()
            order = sorted(range(len(indices)),key=raw[j].__getitem__,reverse=True)
            counts["runner_up"] += order[1] in matches
            margins.append(raw[j][w]-max(raw[j][k] for k in matches))
            a,b = indices[w]
            gold = [(indices[k][0],indices[k][1]) for k in matches]
            if any(a==u or b==v for u,v in gold):
                counts["one_boundary"] += 1
            elif any(a<=v and b>=u for u,v in gold):
                counts["other_overlap"] += 1
            else:
                counts["disjoint"] += 1
    return dict(counts,median_margin=float(torch.tensor(margins).median()))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = "joint" if args.joint else "integrated"
    with Session(Path("train/runs")/folder/("selected.pt" if args.joint else "pca.pt"),device="cuda") as session:
        train,dev,test = examples(Path("train/runs"),session.sp)
        for name,rows in [("dev",dev),("test",test),("train",train)]:
            random.Random(82).shuffle(rows)
            print(json.dumps({name:audit(session,rows[:1903])}),flush=True)
