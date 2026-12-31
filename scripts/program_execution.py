"""Separate program accuracy, executable paths and independent missing-edge recovery."""
from collections import Counter
from pathlib import Path
import json

import torch

from model_core.acquisition import Archive
from model_core.discovery import ExploringFacts
from model_core.native_paths import Facts
from model_core.program_induction import Compiler


def audit(root):
    torch.set_num_threads(2)
    compiler = Compiler.restore(root/"native/compiler.pt")
    archive = Archive(root/"library",None)
    original = Facts(root)
    extra = ExploringFacts(root,archive)
    try:
        titles = [r[0] for r in original.local.execute(
            "SELECT DISTINCT subject FROM facts WHERE kind='directed_by' ORDER BY subject")]
        for phrase,path in [
            ("birth year",("director","birthYear")),
            ("country of the birth place",("director","birthPlace","country")),
            ("capital city of the country of the birthplace",("director","birthPlace","country","capital"))]:
            counts = Counter()
            sample = None
            for title in titles:
                q = f'What is the {phrase} of the director of "{title}"?'
                plan = compiler.compile(q)
                if not plan or plan.steps!=path or plan.subject!=title:
                    counts["rejected_or_different"] += 1
                    continue
                initial = original.execute(plan)
                final = extra.execute(plan)
                counts["original"] += initial["answer"] is not None
                counts[final["reason"]] += 1
                if final["answer"] and not sample:
                    sample = q,final["answer"]
                if final["answer"]:
                    if len(final["steps"])!=len(path):
                        raise ValueError("Missing step")
                    for first,second in zip(final["steps"],final["steps"][1:]):
                        if first["value"]!=second["subject"]:
                            raise ValueError("Unverified intermediate identity")
            print(json.dumps([len(titles),path,counts,sample]),flush=True)
    finally:
        extra.close()
        original.close()
        archive.close()


if __name__=="__main__":
    audit(Path("train/runs"))
