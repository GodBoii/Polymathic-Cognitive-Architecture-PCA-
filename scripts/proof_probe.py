"""Check a learned extraction, document witnesses and transfer beyond two trained steps."""
import json
from pathlib import Path

import torch

from model_core.verified_discovery import Verified


def run(root):
    torch.set_num_threads(2)
    agent = Verified(root)
    settings = json.loads((root/"native/proof-settings.json").read_text())
    try:
        text = "Echo is a 2010 film directed by Ada Gray."
        print(json.dumps(agent.language.extract(text)),flush=True)
        for q in ("What is the capital city of the country of the birthplace of the director of 3 Needles?",
                  "What is the currency of Denmark?", "Who wrote the Hairy Maclary series of books?"):
            result = agent.answer(q,settings,strict=True)
            print(json.dumps(dict(question=q,result=result)),flush=True)
    finally:
        agent.close()


if __name__=="__main__":
    run(Path("train/runs"))
