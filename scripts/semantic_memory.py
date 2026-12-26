"""Search English training questions by learned workspace similarity, preserving provenance."""
import json
from collections import Counter
import math
from pathlib import Path
import re
import sqlite3

import sentencepiece as spm
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline.omni_fetch import checksum
from model_core.recall import Recall


def load(root):
    sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
    model = Recall()
    model.load_state_dict(torch.load(root/"recovery/recall.pt",map_location="cpu",weights_only=True))
    return sp, model.eval()


def terms(text):
    return set(re.findall(r"\w+",text.casefold()))


def rank(questions, similarity, vocabulary):
    """Combine learned similarity with overlap weighted by training document frequency."""
    frequency = Counter(word for row in vocabulary for word in row)
    def weight(word):
        return math.log((1+len(vocabulary))/(1+frequency[word]))
    totals = torch.tensor([sum(map(weight,row)) for row in vocabulary])
    postings = {}
    for i,row in enumerate(vocabulary):
        for word in row:
            postings.setdefault(word,[]).append(i)
    overlap = torch.zeros_like(similarity)
    for i,question in enumerate(questions):
        query = terms(question)
        for word in query:
            overlap[i,postings.get(word,[])] += weight(word)
        overlap[i] *= 2/(totals+sum(map(weight,query))).clamp_min(1e-6)
    return .35*similarity + .65*overlap


@torch.inference_mode()
def vector(sp,model,questions):
    prompts = [torch.tensor(sp.encode("Question: "+q+"\nAnswer:",add_bos=True)) for q in questions]
    inputs = pad_sequence(prompts,batch_first=True,padding_value=3)
    state, _, _ = model.think(inputs.to(next(model.parameters()).device))
    return F.normalize(state,dim=1)


def build(root):
    sp, model = load(root)
    folder = root/"recovery"
    db = sqlite3.connect((folder/"evidence.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        rows = db.execute("SELECT query,answer,origin FROM facts WHERE lang='en' ORDER BY origin").fetchall()
    finally:
        db.close()
    keys = torch.cat([vector(sp,model,[r[0] for r in rows[i:i+64]]) for i in range(0,len(rows),64)])
    torch.save(dict(rows=rows,keys=keys,model=checksum(folder/"recall.pt")),folder/"semantic.pt")
    # Search for the source after removing a word. This probes retrieval, never held-out QA.
    subset = [i for i,r in enumerate(rows) if len(r[0].split())>=6][:256]
    queries = [" ".join(rows[i][0].split()[:-1]) for i in subset]
    nearest = rank(queries,vector(sp,model,queries) @ keys.T,
                   [terms(r[0]) for r in rows]).topk(5).indices
    match = nearest.eq(torch.tensor(subset)[:,None])
    print(json.dumps(dict(index=len(keys),n=len(subset),top1=int(match[:,0].sum()),
                          top5=int(match.any(1).sum()))))


def related(root, question):
    sp,model = load(root)
    folder = root/"recovery"
    memory = torch.load(folder/"semantic.pt",map_location="cpu",weights_only=True)
    if memory["model"] != checksum(folder/"recall.pt"):
        raise ValueError("Rebuild the semantic index for the active decoder")
    scores, indices = rank([question],vector(sp,model,[question]) @ memory["keys"].T,
                           [terms(r[0]) for r in memory["rows"]])[0].topk(3)
    return [dict(question=memory["rows"][i][0],answer=memory["rows"][i][1],
                 source=memory["rows"][i][2],similarity=float(score))
            for score,i in zip(scores,indices) if score >= .45]


if __name__=="__main__":
    torch.set_num_threads(2)
    build(Path("train/runs"))
