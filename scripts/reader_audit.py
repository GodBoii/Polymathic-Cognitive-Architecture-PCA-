"""Recheck answer provenance and replay a stricter echo guard without fitting on labels."""
from pathlib import Path
import json

from scripts.paired_reader import echoes_question


def audit(folder,name):
    def rows(prefix):
        path = folder/f"{prefix}-{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    original = rows("baseline")
    for route in ("paired","reviewed"):
        hits = attempts = gains = losses = echoes = 0
        for (q,t,base),(question,truth,result) in zip(original,rows(route),strict=True):
            if (q,t)!=(question,truth):
                raise ValueError("Split mismatch")
            old,new = base["answer"],result["answer"]
            if result["method"]=="paired":
                if not result["source"] or result["context"][slice(*result["span"])]!=new:
                    raise ValueError("Missing source or invalid span")
                if echoes_question(q,new):
                    echoes += 1
                    new = old
            hits += new in t
            attempts += new is not None
            gains += new in t and old not in t
            losses += old in t and new not in t
        print(name,route,len(original),hits,attempts,gains,losses,echoes)


if __name__=="__main__":
    for name in ("mkqa","transfer"):
        audit(Path("train/runs/private"),name)
