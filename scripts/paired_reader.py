"""Opt-in second opinion on abstentions. Supply a question, or --evaluate for paired audits."""
import argparse
import json
import re
from pathlib import Path

import torch

from data_pipeline.evidence import normalize
from model_core.evidence_loop import Comparison, pick
from model_core.inference import Session
from model_core.library import retrieve
from model_core.recheck import acquire
from model_core.researcher import read, usable
from model_core.second_read import Expert


def eligible(result,review=False):
    if review and result.get("method")=="library" and "operations" in result and result["answer"]:
        return True
    return result["answer"] is None and result["decision"] in {
        "no reliable winner", "insufficient or competing evidence", "no eligible evidence"}


def echoes_question(question,answer):
    """Match contiguous tokens, so multiword names and punctuation work too."""
    query = re.findall(r"\w+",normalize(question))
    value = re.findall(r"\w+",normalize(answer))
    return not value or any(query[i:i+len(value)]==value for i in range(len(query)-len(value)+1))


class Paired:
    def __init__(self,root,device):
        self.state = torch.load(root/"private/comparison.pt",map_location="cpu",weights_only=True)
        self.net = Comparison().eval()
        self.net.load_state_dict(self.state["weights"])
        self.expert = Expert(root/"distil",device)

    @torch.inference_mode()
    def retry(self,session,q,base,review=False):
        if not eligible(base,review):
            return base
        docs = usable(q,retrieve(session.library,q))+usable(q,retrieve(session.english,q))
        docs += session.archive.expand(q,docs)
        docs += acquire(session.search,session.archive.articles,q,docs)
        docs = list({(d["source"],d["context"]):d for d in docs}.values())
        entries = []
        allowed = set()
        for i in range(0,len(docs),16):
            pairs = [(q,d) for d in docs[i:i+16]]
            for group in read(session,pairs,depth=5):
                allowed.update(normalize(r["answer"]) for r in group if r["allowed"])
            for (_,doc),group in zip(pairs,self.expert.read(pairs),strict=True):
                for r in group:
                    r["context"] = doc["context"]
                entries.extend(group)
        for r in entries:
            r["features"].append(int(normalize(r["answer"]) in allowed))
        best = pick(entries,self.net,self.state["passes"],self.state["threshold"])
        if not best or echoes_question(q,best["answer"]):
            return base
        return dict(answer=best["answer"],method="paired",source=best["source"],
                    span=best["bounds"],context=best["context"],score=best["score"],
                    decision="experimental extractive fallback",previous=base["decision"],
                    original_answer=base["answer"],
                    warning="Check this historical passage. Readers can agree on an incorrect answer.")


def evaluate(root,session,reader,name):
    path = root/"private"/f"baseline-{name}.jsonl"
    before = after = attempts = gained = lost = 0
    with path.with_name(f"paired-{name}.jsonl").open("w",encoding="utf8") as out:
        for i,line in enumerate(path.read_text(encoding="utf8").splitlines(),1):
            q,truth,old = json.loads(line)
            new = reader.retry(session,q,old)
            a,b = old["answer"] in truth,new["answer"] in truth
            before += a
            after += b
            attempts += new["answer"] is not None
            gained += b and not a
            lost += a and not b
            print(json.dumps([q,truth,new]),file=out)
            if i%100==0:
                print(name,i,before,after,attempts,flush=True)
    print(name,i,before,after,attempts,gained,lost,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question",nargs="?")
    parser.add_argument("--evaluate",action="store_true")
    args = parser.parse_args()
    if bool(args.question)==args.evaluate:
        parser.error("Choose a question or --evaluate")
    torch.set_num_threads(2)
    root = Path("train/runs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = Paired(root,device)
    with Session(root/"private/natural.pt",device=device,library=root/"library") as session:
        if args.evaluate:
            for name in ("mkqa","transfer"):
                evaluate(root,session,reader,name)
        else:
            print(json.dumps(reader.retry(session,args.question,session.answer(args.question))))
