"""Free-run direct answers on a fixed English sample, with no retrieval or reference input."""
import argparse
import json
from pathlib import Path

import torch

from model_core.inference import Session
from scripts.answer_check import generate, normalize
from scripts.focused_check import english


@torch.inference_mode()
def sample(session, ids, starts):
    results = []
    for batch, lengths in zip(ids.split(16), starts.split(16), strict=True):
        positions = torch.arange(int(lengths.max()))
        prompt = batch[:, :len(positions)].masked_fill(positions >= lengths[:, None], 3)
        answers = generate(session.model.core, prompt, lengths, 24)
        for row, offset, output in zip(batch.tolist(), lengths.tolist(), answers, strict=True):
            expected = session.sp.decode(row[offset:row.index(2)])
            guess = session.sp.decode(output[:output.index(2)] if 2 in output else output)
            prompt_text = session.sp.decode(row[:offset])
            results.append(dict(prompt=prompt_text, reference=expected, generated=guess,
                                exact=guess == expected,
                                normalized=bool(normalize(guess)) and normalize(guess) == normalize(expected)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(2)
    rows, offsets = english(Path("train/runs"))
    for path in parser.parse_args().paths:
        with Session(path, device="cpu") as s:
            result = sample(s, rows[:64], offsets[:64])
        out = path.with_suffix(".direct.json")
        out.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(path.name, len(result), sum(r["exact"] for r in result),
              sum(r["normalized"] for r in result), len({r["generated"] for r in result}), flush=True)
