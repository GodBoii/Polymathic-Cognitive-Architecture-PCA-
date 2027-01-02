"""Compare unassisted model predictions. Evidence is used only to label the test rows."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from model_core.inference import Session
from model_core.topic_decoder import TopicDecoder
from scripts.answer_check import generate
from scripts.focused_check import exact
from train.focused import prompt_batch
from train.topic_memory import ROOT, recent, split_rows, scores


def breakdown(rows, predictions):
    result = {}
    for kind in sorted({r[2] for r in rows}):
        group = [(a, guess) for (_, a, k), guess in zip(rows, predictions, strict=True) if k == kind]
        labels = Counter(a for a, _ in group)
        result[kind] = dict(n=len(group), correct=sum(a == b for a,b in group),
                            distinct=len({b for _,b in group}), constant_best=max(labels.values()))
    return result


@torch.inference_mode()
def run(paths, samples=False, fresh=False):
    _, transfer, unseen = split_rows(recent(ROOT))
    if fresh:
        from data_pipeline.topic_research import TEMPLATES
        forms = {"planet": "Discovery date (year) for planet {s}?",
                 "paper": "Publication year for the work titled {s}?",
                 "book": "Please identify the writer behind {s}."}
        for rows in (transfer, unseen):
            for i, (question, answer, kind) in enumerate(rows):
                left, right = TEMPLATES[kind][3].split("{s}")
                subject = question.removeprefix(left).removesuffix(right)
                rows[i] = (forms[kind].format(s=subject), answer, kind)
    for path in paths:
        with Session(path, device="cpu") as session:
            for name, rows in (("transfer", transfer), ("unseen", unseen)):
                ids, labels = prompt_batch(session.sp, [(q,a) for q,a,_ in rows], "cpu")
                print(path.name, name, exact(session.model.core, ids, labels.ne(-100).long().argmax(1)+1), flush=True)
                if samples:
                    predictions = []
                    for batch, targets in zip(ids.split(16), labels.split(16), strict=True):
                        lengths = targets.ne(-100).long().argmax(1)+1
                        pos = torch.arange(int(lengths.max()))
                        prompt = batch[:, :len(pos)].masked_fill(pos >= lengths[:, None], 3)
                        output = generate(session.model.core, prompt, lengths, 24)
                        predictions.extend(session.sp.decode(o[:o.index(2)] if 2 in o else o) for o in output)
                    print(name, breakdown(rows, predictions), flush=True)
                    tag = "fresh-" if fresh else ""
                    path.with_suffix(f".{tag}{name}.json").write_text(json.dumps(
                        [dict(question=q, reference=a, domain=k, generated=p)
                         for (q,a,k),p in zip(rows, predictions, strict=True)], indent=2))
        del session
    net = TopicDecoder()
    net.load_state_dict(torch.load(ROOT/"topic-head.pt", weights_only=True, map_location="cpu")["weights"])
    for name, rows in (("transfer", transfer), ("unseen", unseen)):
        print("head", name, json.dumps(scores(net.eval(), rows)), flush=True)
        predictions = [answer if confidence >= .9 else "Unknown"
                       for answer,confidence in net.answer([q for q,_,_ in rows])]
        print("head at 0.9", name, breakdown(rows, predictions), "abstained", predictions.count("Unknown"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Use a fifth wording excluded from head selection")
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.paths, args.samples, args.fresh)
