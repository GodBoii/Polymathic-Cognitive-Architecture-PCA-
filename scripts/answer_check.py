"""Free-run the old and new decoders without exposing any answer tokens."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import sentencepiece as spm
import torch

from model_core.recall import Recall
from scripts.omni_eval import load


def normalize(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


@torch.inference_mode()
def generate(model, prompt, lengths, limit):
    memory = model.question_memory(prompt)
    seq = torch.nn.functional.pad(prompt,(0,limit),value=3)
    done = torch.zeros(len(seq),dtype=torch.bool,device=seq.device)
    row = torch.arange(len(seq),device=seq.device)
    output = []
    for i in range(limit):
        logits = model.piece_logits(seq[:,:prompt.size(1)+i],memory)
        next_id = logits[row,lengths+i-1].argmax(1)
        seq[row,lengths+i] = next_id
        output.append(next_id)
        done |= next_id.eq(2)
        if done.all():
            break
    return torch.stack(output,1).tolist()


def main():
    torch.set_num_threads(2)
    root = Path("train/runs")
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    model,*_ = load(root/"continual/latest.pt","cuda")
    decoder = Recall()
    decoder.load_state_dict(torch.load(root/"recovery/recall.pt",map_location="cpu",weights_only=True))
    decoder.eval()
    with np.load(root/"knowledge/examples.npz") as d:
        chosen = np.flatnonzero((d["language"]=="en") & (d["split"]==2))
        ids, offsets = d["ids"][chosen],d["starts"][chosen]
    counts = Counter()
    examples = []
    for i in range(0,len(ids),32):
        rows = ids[i:i+32].tolist()
        starts = offsets[i:i+32]
        prompt = torch.nn.utils.rnn.pad_sequence([torch.tensor(r[:s]) for r,s in zip(rows,starts)],
                                                   batch_first=True,padding_value=3)
        cap = min(48,256-prompt.size(1))
        old = generate(model,prompt.cuda(),torch.tensor(starts,device="cuda"),cap)
        for r,s,o in zip(rows,starts,old):
            ref = sp.decode(r[s:r.index(2)])
            guess,steps = decoder.generate(torch.tensor([r[:s]]),tolerance=.01)
            guesses = dict(original=sp.decode(o[:o.index(2)] if 2 in o else o), recall=sp.decode(guess))
            counts["n"] += 1
            counts["reads"] += steps
            for key,value in guesses.items():
                counts[key+"_exact"] += int(value==ref)
                counts[key+"_normalized"] += int(normalize(value)==normalize(ref))
            if guesses["recall"]==ref:
                examples.append(dict(prompt=sp.decode(r[:s]),answer=ref))
    print(json.dumps(dict(counts=counts,hits=examples)))


if __name__=="__main__":
    main()
