"""Ask current and historical questions about a controlled-English story."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_core.dynamic_world import Retrieval, ask
from model_core.event_reader import load_reader
from model_core.language_workspace import load_models

DEMO = ("A ball is inside a box. John carries the box into the kitchen. "
        "He removes the ball and takes it to the garden. Mary moves the empty box into the office.")
QUESTIONS = ["Where is the ball?", "Where was the ball previously?",
             "Where is the box?", "Where was the ball before event 2?"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--story", default=DEMO)
    parser.add_argument("--ask", action="append", help="Repeat this option for more questions")
    parser.add_argument("--pronouns", type=json.loads, default={}, help='Example: {"john":"he","mary":"she"}')
    parser.add_argument("--root", type=Path, default=Path("train/runs"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not isinstance(args.pronouns, dict):
        parser.error("Expected a JSON object for pronouns")
    reader = load_reader(args.root/"dynamic"/f"event.{args.seed}.pt")
    renderer, workspace = load_models(args.root/"language_v2"/f"reader.{args.seed}.pt",
                                      args.root/"structured"/f"aligned.{args.seed}.0.pt")
    if not args.ask and args.story != DEMO:
        parser.error("Provide --ask with a custom story")
    try:
        result = ask(reader, renderer, Retrieval(workspace), args.story, args.ask or QUESTIONS,
                     {str(k).lower(): str(v).lower() for k, v in args.pronouns.items()})
    except ValueError as exc:
        print(json.dumps(dict(status="rejected", reason=str(exc))))
        raise SystemExit(2)
    print(json.dumps(result if args.trace else result["answers"], indent=2))


if __name__ == "__main__":
    main()
