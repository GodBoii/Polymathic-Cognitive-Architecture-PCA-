"""Counterfactual and modality checks using only the integrated inference checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from model_core.inference import Session
from train.landing import score, worlds


def check(session):
    question = "Where was Mira born?"
    answers = []
    for passage in ["Mira was born in Oslo in 1902.", "Mira was born in Lima in 1902.",
                    "The ship left London in 1950.", "Mira worked in London in 1920.",
                    "Mira was born in Rome. Mira was born in Lima."]:
        answers.append(session.answer(question,passage))
    chain = session.answer("What is the outermost container of key?",
                           "bag is in car. key is in pouch. pouch is in bag.")
    stored = session.answer("How long did it take the twin towers to be built?")
    missing = session.answer("What is the population of Zzqxrax City?")
    media = session.render_media("run")
    for tensor in media.values():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("Invalid media")
    layouts = worlds()[1].to(session.device)
    return dict(answers=answers,chain=chain,stored=stored,missing=missing,
                media={k:list(v.shape) for k,v in media.items()},
                planning=score(session.model.pilot,layouts,"verified"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,default=Path("train/runs/integrated/pca.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with Session(args.bundle) as session:
        print(json.dumps(check(session)))
