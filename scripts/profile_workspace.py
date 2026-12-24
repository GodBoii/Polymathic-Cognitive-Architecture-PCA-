"""One local 28M-parameter training update on the original v5 tensor shapes."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core import ModelConfig, build_model
from train.train_step import build_optimizers
from argparse import Namespace


def rows(suffix):
    root = Path("data_pipeline/artifacts/phase1_v5" + suffix)
    return np.concatenate([np.load(path) for path in sorted(root.glob("*.npy"))])


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This profile measures CUDA memory. Use a CUDA PyTorch environment.")
    train = rows("_local_train")
    membership = set(map(bytes, train))
    first = next(row for row in rows("") if bytes(row) not in membership)
    x = torch.tensor(first[4032:4160].astype("int64"), device="cuda").unsqueeze(0)
    batch = torch.tensor(train[:1, 4032:4160].astype("int64"), device="cuda")
    cfg = json.loads(Path("train/presets/ablation_three_phase_v5_base.json").read_text())
    torch.manual_seed(42)
    model = build_model(ModelConfig(**cfg["Model_Architecture"])).cuda()
    optimizers = build_optimizers(model, Namespace(optimizer="muon", lr=.0002, weight_decay=.01))
    with torch.no_grad():
        out = model.eval()(x, labels=x)
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      params=sum(p.numel() for p in model.parameters()), initial_loss=out["loss"].item(),
                      copy_rate=float((out["logits"][:, :-1].argmax(-1) == x[:, :-1]).float().mean()))
        del out
    torch.cuda.reset_peak_memory_stats()
    out = model.train()(batch, labels=batch, return_aux_losses=True)
    (out["loss"] + out["aux_losses"]["total_aux_loss"]).backward()
    result["write_gradient_norms"] = model.token_to_latent.in_proj_weight.grad.view(3, -1).norm(dim=1).tolist()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    for opt in optimizers:
        opt.step()
    result["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    print(json.dumps(result))


if __name__ == "__main__":
    main()
