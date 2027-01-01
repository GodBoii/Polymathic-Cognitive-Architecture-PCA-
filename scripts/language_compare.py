"""Compare unified checkpoints using identical reading and wrong-passage rows."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

from data_pipeline.grammar import contrasts
from data_pipeline.meaning_pairs import encode
from model_core.event_bridge import bind, restore_event
from model_core.inference import Session
from scripts.event_challenge import examples
from scripts.grammar_check import FRESH, PAIRS, PROBES, score
from scripts.independent_qa import evaluate, sample
from scripts.meaning_benchmark import binary_report
from train.semantic_loop import support


def mismatches(rows):
    for i, (_, question, answers) in enumerate(rows):
        passage = rows[(i + len(rows)//2) % len(rows)][0]
        if all(a.casefold() not in passage.casefold() for a in answers):
            yield passage, question, set()


def probes():
    distinct = {(bind(q, p), bind(q, n)): (q, p, n) for _, q, p, n in contrasts(held_out=True)}
    rows = [("grammar", *row) for row in distinct.values()]
    rows.extend(("events", q, pos, neg) for _, q, pos, neg in examples())
    rows.extend(("handwritten", *row) for row in PAIRS + PROBES + FRESH)
    return rows


@torch.inference_mode()
def language_scores(net, tests, science, cutoff):
    score(net, tests, cutoff)
    x, gold = science
    values = torch.cat([support(*net(batch)) for batch in x.split(192)])
    print("SciTail", binary_report(values, gold, cutoff))


def compare(root, paths, ablate=False):
    rows = sample(root, fresh=True)
    wrong = list(mismatches(rows))[:256]
    tests = probes()
    cutoff = json.loads((root / "meaning/frozen.json").read_text())["nli"]
    print("Standalone grammar5m")
    data = pq.read_table(root / "meaning/snli_format-test.parquet").to_pylist()
    labels = {"entails": True, "entailment": True, "neutral": False}
    science = (torch.tensor([encode(*bind(r["sentence2"], r["sentence1"])) for r in data], device="cuda"),
               torch.tensor([labels[r["gold_label"]] for r in data], device="cuda"))
    language_scores(restore_event(root / "meaning", "cuda", "grammar5m.pt"), tests, science, cutoff)
    for path in paths:
        with Session(path, device="cuda") as session:
            print(path.name, session.language_step, flush=True)
            if session.language_step is not None:
                language_scores(session.model.workspace.language.grammar, tests, science, cutoff)
            reading = evaluate(session, rows)[0]
            mismatch = evaluate(session, wrong)[0]
            print(json.dumps(dict(reading=reading, wrong_accepted=mismatch["accepted"],
                                  wrong_n=len(wrong))), flush=True)
            if ablate and session.language_step is not None:
                # Only this in-memory session is changed. Keep trained QA heads fixed.
                session.model.workspace.language = None
                print("Without grammar", evaluate(session, rows)[0],
                      "wrong accepted", evaluate(session, wrong)[0]["accepted"], flush=True)
        del session


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("bundles", nargs="*", type=Path)
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    root = Path("train/runs")
    folder = root / "private"
    compare(root, args.bundles or
            [folder / name for name in ("pca.pt", "expanded.pt", "language/best.pt")], args.ablate)
