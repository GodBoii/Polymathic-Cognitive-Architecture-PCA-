"""Compare fixed-threshold pair accuracy before and after grammar training."""
from collections import defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

from data_pipeline.grammar import contrasts
from data_pipeline.meaning_pairs import encode
from model_core.event_bridge import bind, restore_event
from model_core.meaning_qa import restore
from scripts.event_challenge import examples
from scripts.meaning_benchmark import binary_report
from scripts.meaning_examples import PAIRS
from train.semantic_loop import support


FRESH = [
    ("Ruth paid Kai.", "Kai was paid in cash by Ruth.", "Ruth was paid in cash by Kai."),
    ("Joel phoned Mia.", "Joel, who works with Al, phoned Mia.", "Al, who works with Joel, phoned Mia."),
    ("Ted was not picked.", "Lea was picked instead of Ted.", "Ted was picked instead of Lea."),
    ("Liz received a ball from Kay.", "Kay tossed Liz a ball.", "Liz tossed Kay a ball."),
    ("Rob finished before Eva.", "Pia finished after Rob but before Eva.", "Pia finished after Eva but before Rob."),
    ("Is the sentence grammatical?", "Each of the doors is locked.", "Each of the doors are locked."),
    ("Is the sentence grammatical?", "My friends from work are late.", "My friends from work is late."),
    ("Is the sentence grammatical?", "He has a camera.", "He have a camera."),
]


PROBES = [
    ("Lila thanked Sam.", "Sam was thanked by Lila yesterday.", "Lila was thanked by Sam yesterday."),
    ("Ana saw Tim.", "Ana, whose brother is Max, saw Tim.", "Max, whose sister is Ana, saw Tim."),
    ("Omar did not leave.", "Ava left but Omar stayed.", "Omar left but Ava stayed."),
    ("Ben received a note from Jo.", "Jo handed the note to Ben.", "Ben handed the note to Jo."),
    ("May arrived before Lou.", "May came first, then Joe, then Lou.", "Lou came first, then Joe, then May."),
    ("Is the sentence grammatical?", "The box of pencils is open.", "The box of pencils are open."),
    ("Is the sentence grammatical?", "Those birds in the tree are loud.", "Those birds in the tree is loud."),
    ("Is the sentence grammatical?", "She walks to school.", "She walk to school."),
]


@torch.inference_mode()
def score(net, rows, threshold):
    groups = defaultdict(list)
    for family, claim, pos, neg in rows:
        groups[family].append([encode(*bind(claim, text)) for text in (pos, neg)])
    for family, pairs in groups.items():
        x = torch.tensor(pairs, device=next(net.parameters()).device).flatten(0, 1)
        scores = torch.cat([support(*net(batch)) for batch in x.split(256)])
        pos, neg = scores.view(-1, 2).unbind(1)
        both = (pos >= threshold) & (neg < threshold)
        print(f"{family:18} both {int(both.sum()):4}/{len(pairs)} ranked {int((pos > neg).sum())}")


@torch.inference_mode()
def science_transfer(folder, device, threshold, checkpoints):
    rows = pq.read_table(folder / "snli_format-test.parquet").to_pylist()
    labels = {"entails": True, "entailment": True, "neutral": False}
    gold = torch.tensor([labels[r["gold_label"]] for r in rows], device=device)
    for name in ("meaning.pt", *checkpoints):
        base = name == "meaning.pt"
        net = restore(folder, device) if base else restore_event(folder, device, name)
        inputs = [(row["sentence2"], row["sentence1"]) for row in rows]
        x = torch.tensor([encode(*(pair if base else bind(*pair))) for pair in inputs], device=device)
        values = torch.cat([support(*net(batch)) for batch in x.split(192)])
        print("SciTail", name, binary_report(values, gold, threshold))


if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = Path("train/runs/meaning")
    threshold = json.loads((folder / "frozen.json").read_text())["nli"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(contrasts(held_out=True))
    distinct = {(bind(q, p), bind(q, n)): (q, p, n) for _, q, p, n in rows}
    rows.extend(("distinct grammar", *row) for row in distinct.values())
    rows.extend(examples())
    rows.extend(("previous", *row) for row in PAIRS)
    rows.extend(("new prose", *row) for row in PROBES)
    rows.extend(("fresh prose", *row) for row in FRESH)
    checkpoints = ["varied.pt", "grammar.pt"]
    if (folder / "grammar5m.pt").is_file():
        checkpoints.append("grammar5m.pt")
    for name in checkpoints:
        model = restore_event(folder, device, name)
        print(name, sum(p.numel() for p in model.parameters()))
        score(model, rows, threshold)
    science_transfer(folder, device, threshold, checkpoints)
