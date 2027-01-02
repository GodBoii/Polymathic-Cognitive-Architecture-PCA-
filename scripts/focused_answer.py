"""Generate directly with the unified decoder, optionally using ranked evidence."""
import argparse
import json
from pathlib import Path

import torch

from model_core.grounded_decoder import generate, yes_no
from model_core.inference import Session


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--context", default="")
    parser.add_argument("--verify", action="store_true", help="Check supported factual answers against local evidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", action="store_true", help="Allow unsupported text in passage mode")
    mode.add_argument("--yes-no", action="store_true", help="Use the context-first yes/no decoder")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--bundle", type=Path, default=Path("train/runs/private/foundation/latest.pt"))
    weights.add_argument("--accepted", action="store_true", help="Use the autonomous controller's accepted weights")
    weights.add_argument("--topic", action="store_true", help="Run only the learned catalog answer head offline")
    args = parser.parse_args()
    if args.yes_no and not args.context.strip():
        parser.error("--yes-no requires --context")
    if args.topic:
        if args.context or args.verify or args.raw:
            parser.error("--topic uses only a question and the learned weights")
        from model_core.topic_decoder import TopicDecoder
        torch.set_num_threads(2)
        net = TopicDecoder()
        path = Path("train/runs/private/foundation/auto/web/topic-head.pt")
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["weights"])
        answer, confidence = net.eval().answer([args.question])[0]
        print(answer if confidence >= .9 else "Unknown")
        raise SystemExit
    if args.accepted:
        from scripts.learning_status import status
        args.bundle = Path(status(Path("train/runs/private/foundation/auto"))["model"])
    torch.set_num_threads(2)
    with Session(args.bundle, device="cpu") as session:
        if args.yes_no:
            answer = yes_no(session, args.question, args.context)
        else:
            answer = generate(session, args.question, args.context, require_span=not args.raw)
        if args.verify:
            from data_pipeline.web_facts import verify_answer
            print(json.dumps(dict(generated=answer, verification=verify_answer(args.question, answer)), indent=2))
        else:
            print(answer)
