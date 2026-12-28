"""Optional frozen extractive expert. Every answer must point to a source substring."""
from pathlib import Path
import re

import torch

from data_pipeline.evidence import normalize
from model_core.library import terms
from model_core.researcher import compatible


def candidates(question, doc, offsets, start, end, probability):
    text = doc["context"]
    rows = []
    for i, j, score in zip(start, end, probability):
        lo, hi = offsets[i][0], offsets[j][1]
        if not 0 <= lo < hi <= len(text) or score <= 0:
            continue
        value = text[lo:hi]
        if not compatible(question, value) or not normalize(value):
            continue
        if normalize(value) in normalize(question).split():
            continue
        if lo and text[lo-1].isalnum() and value[0].isalnum():
            continue
        if hi < len(text) and text[hi].isalnum() and value[-1].isalnum():
            continue
        if re.search(r"\b(year|what year)\b", question.lower()):
            match = re.fullmatch(r"(?:\d{1,2} )?(?:[A-Za-z]+ )?(\d{4})", value)
            if match:
                lo += match.start(1)
                value = text[lo:hi]
        query = set(terms(question))
        nearby = set(terms(text[max(0,lo-100):hi+100]))
        features = [score, doc["coverage"], len(query & nearby)/max(1,len(query)),
                    len(query & set(terms(doc["title"])))/max(1,len(query)),
                    int(value.istitle()), int(value.isnumeric()), min(len(value),60)/60,
                    int(bool(doc.get("recheck"))), int("mention" in doc)]
        rows.append(dict(answer=value, source=doc["source"], bounds=[lo,hi], features=features))
        if len(rows) == 2:
            break
    return rows


class Expert:
    def __init__(self, folder=Path("train/runs/distil"), device="cuda"):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.network = AutoModelForQuestionAnswering.from_pretrained(
            folder, local_files_only=True, use_safetensors=True).to(device).eval()
        if self.network.device.type == "cuda":
            self.network.half()

    @torch.inference_mode()
    def read(self, pairs):
        if not pairs:
            return []
        batch = self.tokenizer([q for q,d in pairs], [d["context"] for q,d in pairs],
                               padding=True, truncation="only_second", max_length=320,
                               return_offsets_mapping=True, return_tensors="pt")
        offsets = batch.pop("offset_mapping").tolist()
        mask = torch.tensor([[v == 1 for v in batch.sequence_ids(i)] for i in range(len(pairs))],
                            device=self.network.device)
        out = self.network(**batch.to(self.network.device))
        def probabilities(x):
            return x.float().masked_fill(~mask, -1e9).softmax(-1)*mask
        a, b = probabilities(out.start_logits), probabilities(out.end_logits)
        width = 14
        scores = a[:,:,None]*torch.nn.functional.pad(b,(0,width-1)).unfold(1,width,1)
        scores, idx = scores.flatten(1).topk(8)
        left = idx//width
        right = (left+idx%width).clamp_max(a.size(1)-1)
        return [candidates(q,d,o,i,j,p) for (q,d),o,i,j,p in zip(
            pairs,offsets,left.tolist(),right.tolist(),scores.tolist(),strict=True)]
