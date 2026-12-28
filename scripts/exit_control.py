"""Compare trained exits with random exits under identical cached search budgets."""
from pathlib import Path
import json

import torch

from model_core.inference import Session
from train.operation_loop import evaluate


@torch.inference_mode()
def check(session,data,settings):
    x,y = data["x"],data["y"]
    logits = torch.cat([session.operations(session.model.core.encoder,b.to(session.device)).cpu()
                        for b in x.split(64)])
    policy = evaluate(y,logits,settings)
    gen = torch.Generator().manual_seed(422)
    draws = [evaluate(y,logits[torch.randperm(len(y),generator=gen)],settings) for _ in range(500)]
    if not all(row["exits"]==policy["exits"] for row in draws):
        raise ValueError("Exit counts changed")
    return dict(exact=policy["exact"],exits=policy["exits"],
                shuffled_mean=sum(r["exact"] for r in draws)/len(draws),
                shuffled_at_least_as_good=sum(r["exact"]>=policy["exact"] for r in draws))


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    data = torch.load(root/"private/stage2.pt",weights_only=True)
    with Session(root/"private/staged.pt",device="cuda",library=root/"library") as s:
        for name,settings in (("budget",s.budget_settings),("cautious",s.cautious_settings)):
            print(json.dumps({name:check(s,data,settings)}))
