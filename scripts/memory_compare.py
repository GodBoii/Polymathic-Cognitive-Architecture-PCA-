"""Compare identical questions without retrieval, source access during generation or candidate lists."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.topic_research import ROOT, group, recent
from model_core.inference import Session
from model_core.factual_memory import rephrase
from model_core.topic_decoder import TopicDecoder
from scripts.answer_check import generate
from train.factual_memory import curriculum, TEST
from train.topic_memory import split_rows


ALTERNATE = {
    "planet": "In which year was {s} discovered?",
    "book": "Who authored {s}?",
    "paper": "What is the publication date of {s}?",
    "capital": "Could you tell me the capital city of {s}?",
    "number": "What is the atomic number for {s}?",
    "symbol": "Give me the chemical symbol of {s}.",
}


def evaluation_rows(folder, alternate=False):
    known = curriculum(folder)
    groups = defaultdict(list)
    old = {q for q, _, _ in split_rows(recent(folder))[1]}
    from data_pipeline.topic_research import TEMPLATES
    for kind, subject, answer in known:
        previous = kind in TEMPLATES and TEMPLATES[kind][3].format(s=subject) in old
        groups["original" if previous else "expanded"].append((kind, subject, answer))
    for row in recent(folder):
        if row["agreed"] and group(row)<2 and len(row["value"].encode()) < 40:
            groups["unseen"].append((row["kind"], row["subject"], row["value"]))
    samples = []
    forms = ALTERNATE if alternate else TEST
    for key, rows in groups.items():
        rng = random.Random(901)
        for kind in sorted(TEST):
            pool = [r for r in rows if r[0]==kind]
            for _, subject, answer in rng.sample(pool, min(32, len(pool))):
                samples.append((key, kind, forms[kind].format(s=subject), answer))
    return samples


def baseline(session, qs):
    prompts = [torch.tensor(session.sp.encode("Question: "+q+"\nAnswer:", add_bos=True)) for q in qs]
    lengths = torch.tensor([len(p) for p in prompts])
    raw = generate(session.model.core, pad_sequence(prompts, batch_first=True, padding_value=3), lengths, 24)
    return [(session.sp.decode(r[:r.index(2)] if 2 in r else r), 1.) for r in raw]


def summarize(rows, guesses):
    totals = defaultdict(Counter)
    for (group_name, kind, _, answer), (guess, score) in zip(rows, guesses, strict=True):
        for key in (group_name, group_name+"/"+kind):
            counts = totals[key]
            counts["n"] += 1
            counts["raw"] += int(answer==guess)
            counts["attempted"] += int(score>=.9 and guess!="Unknown")
            counts["correct"] += int(answer==guess and score>=.9)
    return totals


@torch.inference_mode()
def compare(paths, folder=ROOT, alternate=False):
    rows = evaluation_rows(folder, alternate)
    questions = [r[2] for r in rows]
    results = {}
    old = TopicDecoder()
    old.load_state_dict(torch.load(folder/"pre-integration.pt", weights_only=True, map_location="cpu")["weights"])
    results["standalone"] = old.eval().answer(questions)
    for path in paths:
        with Session(path, device="cpu") as session:
            ws = session.model.workspace
            if hasattr(ws, "factual"):
                rewritten = [rephrase(q) for q in questions]
                if not all(rewritten):
                    raise ValueError("Unsupported test relation")
                for rounds in (0, 3):
                    results[f"{path.name}-{rounds}"] = ws.factual.answers(questions, ws.refine, rounds)
                    results[f"{path.name}-normalized-{rounds}"] = ws.factual.answers(rewritten, ws.refine, rounds)
            else:
                results[path.name] = [prediction for i in range(0,len(rows),16)
                                      for prediction in baseline(session, questions[i:i+16])]
        del session, ws
    reports = {key:summarize(rows, answers) for key,answers in results.items()}
    for name, stats in reports.items():
        print(name, json.dumps({k:v for k,v in stats.items() if "/" not in k}), flush=True)
    output = "alternate.json" if alternate else "comparison.json"
    (folder/output).write_text(json.dumps(dict(metrics=reports, questions=rows, predictions=results),
                                                     indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--alternate", action="store_true")
    torch.set_num_threads(2)
    args = parser.parse_args()
    compare(args.paths, alternate=args.alternate)
