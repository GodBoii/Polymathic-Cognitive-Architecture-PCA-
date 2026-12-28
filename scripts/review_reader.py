"""Allow the comparison network to replace passage answers, preserving structured routes."""
import argparse
import json
from pathlib import Path

import torch

from model_core.inference import Session
from scripts.paired_reader import Paired


def check(session,reader,folder,name):
    def rows(prefix):
        path = folder/f"{prefix}-{name}.jsonl"
        return map(json.loads,path.read_text(encoding="utf8").splitlines())
    gained = lost = hits = attempted = changed = 0
    with (folder/f"reviewed-{name}.jsonl").open("w",encoding="utf8") as out:
        for i,(initial,retry) in enumerate(zip(rows("baseline"),rows("paired"),strict=True),1):
            q,truth,base = initial
            if initial[:2]!=retry[:2]:
                raise ValueError("Out of order evaluation cache")
            # Abstentions have already undergone the identical comparison.
            result = retry[2] if base["answer"] is None else reader.retry(session,q,base,review=True)
            a,b = base["answer"],result["answer"]
            changed += a is not None and b!=a
            gained += b in truth and a not in truth
            lost += a in truth and b not in truth
            hits += b in truth
            attempted += b is not None
            print(json.dumps([q,truth,result]),file=out)
    print(name,i,hits,attempted,gained,lost,changed,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question",nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path("train/runs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = Paired(root,device)
    with Session(root/"private/natural.pt",device=device,library=root/"library") as session:
        if args.question:
            print(json.dumps(reader.retry(session,args.question,session.answer(args.question),review=True)))
        else:
            for name in ("mkqa","transfer"):
                check(session,reader,root/"private",name)
