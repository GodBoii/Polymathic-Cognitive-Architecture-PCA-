"""Generate directly with the unified decoder, optionally using ranked evidence."""
import argparse
from pathlib import Path

import torch

from model_core.grounded_decoder import generate
from model_core.inference import Session


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--context", default="")
    parser.add_argument("--raw", action="store_true", help="Allow unsupported text in passage mode")
    parser.add_argument("--bundle", type=Path, default=Path("train/runs/private/foundation/latest.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with Session(args.bundle, device="cpu") as session:
        print(generate(session, args.question, args.context, require_span=not args.raw))
