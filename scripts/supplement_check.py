"""Compare continued checkpoints on fixed, excluded supplemental questions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline.instruction_pairs import example
from data_pipeline.knowledge import split
from data_pipeline.transfer_training import key, rows
from model_core.inference import Session
from scripts.focused_check import english, exact, instructions
from train.focused import prompt_batch


def held(folder, name, sp, n=128):
    selected = {}
    for row in rows(folder/f"{name}.parquet"):
        q = row["question"].strip()
        if split(key(q)) != 2 or (name == "nq" and not row["answer"]):
            continue
        if name == "nq":
            context, answer = "", row["answer"][0]
        else:
            context, answer = row["passage"], "yes" if row["answer"] else "no"
        item = example(sp, dict(instruction=q, context=context, response=answer))
        if item is not None and 0 not in item[0]:
            selected[key(q)] = item
        if len(selected) == n:
            break
    if len(selected) != n:
        raise ValueError(f"Insufficient held-out rows for {name}")
    ids, starts, _ = zip(*selected.values())
    return torch.tensor(np.stack(ids)).long(), torch.tensor(starts)


def bool_report(core, sp, ids, starts):
    """Separate exact yes and no generation from simply favoring the majority."""
    yes = sp.encode("yes", add_eos=True)
    totals = dict(yes=0, no=0, yes_hits=0, no_hits=0)
    for batch, offsets in zip(ids.split(8), starts.split(8), strict=True):
        batch = batch[:, :int(batch.ne(3).sum(1).max())]
        positions = torch.arange(batch.size(1))
        prompt = batch.masked_fill(positions[None] >= offsets[:, None], 3)[:, :int(offsets.max())]
        logits = core.piece_logits(batch[:, :-1], core.question_memory(prompt))
        target = batch[:, 1:]
        matches = ((logits.argmax(2) == target) | target.eq(3) |
                   (positions[None, 1:] < offsets[:, None])).all(1)
        for row, offset, match in zip(batch, offsets, matches, strict=True):
            answer = row[offset:]
            label = "yes" if answer[answer.ne(3)].tolist() == yes else "no"
            totals[label] += 1
            totals[label+"_hits"] += int(match)
    return totals


@torch.inference_mode()
def compare(root, paths):
    batches = {"english": english(root)}
    for path in paths:
        step = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["foundation_step"]
        with Session(path, device="cpu") as s:
            if "nq" not in batches:
                for name in ("nq", "boolq"):
                    batches[name] = held(root/"foundation", name, s.sp)
                ids, labels = prompt_batch(s.sp, list(instructions()), "cpu")
                batches["instructions"] = ids, labels.ne(-100).long().argmax(1)+1
            report = {name:exact(s.model.core, *batch) for name,batch in batches.items()}
            report["boolq"].update(bool_report(s.model.core, s.sp, *batches["boolq"]))
            print(json.dumps(dict(step=step, **report)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    compare(Path("train/runs"), parser.parse_args().paths)
